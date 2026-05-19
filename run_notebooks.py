#!/usr/bin/env python3
"""
统一的 Notebook 执行入口
=====================================
按顺序执行 Chapter 3 到 Chapter 8 的 notebook，
包含依赖检查、数据文件检查和友好的错误提示。

用法:
    python run_notebooks.py              # 执行所有 notebook
    python run_notebooks.py --check      # 仅检查环境，不执行
    python run_notebooks.py --ch 3       # 仅执行 Chapter 3
    python run_notebooks.py --ch 3-5     # 执行 Chapter 3 到 5
    python run_notebooks.py --ch 3,5,7   # 执行指定的 Chapter
    python run_notebooks.py --install 3  # 安装 Chapter 3 的依赖
    python run_notebooks.py --output-dir ./outputs  # 指定输出目录
"""

import os
import sys
import json
import argparse
import subprocess
from pathlib import Path
from typing import List, Dict, Tuple, Optional

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from src import (
    DATA_DIR,
    DATA_RAW_DIR,
    OUTPUTS_DIR,
    NOTEBOOKS_DIR,
    get_data_path,
)

from setup_utils import (
    PROJECT_ROOT,
    ChapterConfig,
    PackageInfo,
    Color,
    print_header,
    print_success,
    print_error,
    print_warning,
    print_info,
    cprint,
    get_chapter_config,
    check_chapter_requirements,
    check_multiple_chapters,
    print_combined_report,
    get_install_command,
    get_chapter_install_commands,
    check_package,
)


NOTEBOOK_ORDER = [3, 4, 5, 6, 7, 8]


def parse_chapter_range(chapter_str: str) -> List[int]:
    """解析章节范围参数"""
    if "-" in chapter_str:
        start, end = map(int, chapter_str.split("-"))
        return list(range(start, end + 1))
    elif "," in chapter_str:
        return list(map(int, chapter_str.split(",")))
    else:
        return [int(chapter_str)]


def print_missing_report(check_results: Dict) -> None:
    """打印缺失的依赖报告"""
    config = check_results["config"]

    if check_results["missing_required"]:
        print(f"\n{Color.BOLD}{Color.RED}缺失的必需依赖:{Color.RESET}")
        for pkg in check_results["missing_required"]:
            print(f"  - {pkg.name}{pkg.version or ''}: {pkg.description}")
        cmd = get_install_command(check_results["missing_required"])
        print(f"\n{Color.BOLD}安装命令:{Color.RESET}")
        print(f"  {Color.CYAN}{cmd}{Color.RESET}")

    if check_results["missing_optional"]:
        print(f"\n{Color.BOLD}{Color.YELLOW}缺失的可选依赖:{Color.RESET}")
        for pkg in check_results["missing_optional"]:
            print(f"  - {pkg.name}{pkg.version or ''}: {pkg.description}")
        cmd = get_install_command(check_results["missing_optional"])
        print(f"\n{Color.BOLD}安装命令:{Color.RESET}")
        print(f"  {Color.CYAN}{cmd}{Color.RESET}")

    if check_results["missing_data"]:
        print(f"\n{Color.BOLD}{Color.RED}缺失的数据文件:{Color.RESET}")
        for data_file in check_results["missing_data"]:
            print(f"  - {data_file}")
        print_info(f"请确保 {DATA_RAW_DIR} 目录存在并包含上述文件")


def install_chapter_dependencies(chapter: int, include_optional: bool = False) -> bool:
    """安装指定章节的依赖"""
    config = get_chapter_config(chapter)
    if not config:
        print_error(f"未知章节: {chapter}")
        return False

    print_header(f"安装 Chapter {chapter}: {config.name} 的依赖")

    commands = get_chapter_install_commands(chapter)

    if "required" in commands:
        print_info("安装必需依赖...")
        print(f"  命令: {commands['required']}")
        try:
            result = subprocess.run(
                commands["required"],
                shell=True,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if result.returncode == 0:
                print_success("必需依赖安装成功")
            else:
                print_error(f"必需依赖安装失败: {result.stderr}")
                return False
        except subprocess.TimeoutExpired:
            print_error("安装超时")
            return False
        except Exception as e:
            print_error(f"安装时出错: {e}")
            return False

    if include_optional and "optional" in commands:
        print_info("安装可选依赖...")
        print(f"  命令: {commands['optional']}")
        try:
            result = subprocess.run(
                commands["optional"],
                shell=True,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if result.returncode == 0:
                print_success("可选依赖安装成功")
            else:
                print_warning(f"可选依赖安装失败: {result.stderr}")
        except subprocess.TimeoutExpired:
            print_warning("可选依赖安装超时")
        except Exception as e:
            print_warning(f"可选依赖安装时出错: {e}")

    return True


def check_python_version() -> bool:
    """检查 Python 版本"""
    print_header("Python 版本检查")
    version = sys.version_info
    print_info(f"当前 Python 版本: {version.major}.{version.minor}.{version.micro}")

    if version.major >= 3 and version.minor >= 8:
        print_success("Python 版本符合要求 (>= 3.8)")
        return True
    else:
        print_error(f"Python 版本过低，需要 3.8+，当前为 {version.major}.{version.minor}")
        print_info("请升级 Python 版本后再继续")
        return False


def check_data_dir() -> bool:
    """检查数据目录"""
    print_header("数据目录检查")
    data_dir = DATA_RAW_DIR
    if data_dir.exists():
        files = list(data_dir.glob("*"))
        print_success(f"数据目录存在 ({data_dir})，包含 {len(files)} 个文件")
        for f in files:
            if f.is_file():
                size = f.stat().st_size
                print(f"  - {f.name}: {size:,} 字节")
        return True
    else:
        print_error(f"数据目录不存在: {data_dir}")
        return False


def execute_notebook(
    notebook_path: Path,
    output_dir: Path,
    timeout: int = 600,
) -> Tuple[bool, str, Optional[Path]]:
    """
    执行单个 notebook

    返回:
        (是否成功, 错误信息, 输出文件路径)
    """
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / notebook_path.name

    print_info(f"正在执行: {notebook_path.name}")
    print_info(f"输出目录: {output_dir}")

    try:
        with open(notebook_path, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)

        client = NotebookClient(
            nb,
            timeout=timeout,
            kernel_name="python3",
            root=str(PROJECT_ROOT),
            allow_errors=False,
        )

        client.execute()

        with open(output_file, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)

        print_success(f"执行完成，结果已保存到: {output_file.name}")
        return True, "", output_file

    except CellExecutionError as e:
        error_msg = str(e)
        print_error(f"执行失败: {notebook_path.name}")

        error_log = output_dir / f"{notebook_path.stem}.error.log"
        with open(error_log, "w", encoding="utf-8") as f:
            f.write(error_msg)

        print_error(f"错误信息已保存到: {error_log}")

        lines = error_msg.split("\n")
        short_error = lines[0] if lines else "未知错误"
        if len(short_error) > 100:
            short_error = short_error[:97] + "..."
        print_info(f"错误摘要: {short_error}")

        return False, error_msg, error_log

    except Exception as e:
        error_msg = f"执行时发生未知错误: {str(e)}"
        print_error(error_msg)
        return False, error_msg, None


def run_selected_notebooks(
    chapters: List[int],
    output_dir: Path,
    timeout: int = 600,
    stop_on_failure: bool = True,
) -> Dict:
    """执行选定的 notebook"""
    print_header("Notebook 执行")

    chapters = sorted(set(chapters) & set(NOTEBOOK_ORDER))
    if not chapters:
        print_error("没有有效的章节可执行")
        return {"success": False, "executed": [], "failed": []}

    print_info(f"将按顺序执行以下 {len(chapters)} 个 notebook:")
    for i, ch in enumerate(chapters, 1):
        config = get_chapter_config(ch)
        if config:
            print(f"  {i}. Chapter {ch}: {config.name}")

    results = {"success": True, "executed": [], "failed": []}

    for ch in chapters:
        config = get_chapter_config(ch)
        if not config:
            continue

        print(f"\n{Color.BOLD}[{ch}/8] {config.name}{Color.RESET}")
        print("-" * 60)

        check_result = check_chapter_requirements(ch)

        if not check_result["required_ok"]:
            print_error(f"Chapter {ch} 缺少必需依赖，跳过执行")
            print_missing_report(check_result)
            print(f"\n{Color.BOLD}快速修复:{Color.RESET}")
            print(f"  安装命令: {Color.CYAN}python run_notebooks.py --install {ch}{Color.RESET}")

            results["failed"].append({
                "chapter": ch,
                "name": config.name,
                "error": "缺少必需依赖",
                "log_file": None,
            })
            results["success"] = False

            if stop_on_failure:
                print_warning("已停止执行。修复依赖后可重新运行。")
                break
            continue

        if not check_result["data_ok"]:
            print_error(f"Chapter {ch} 缺少数据文件，跳过执行")
            print_missing_report(check_result)
            results["failed"].append({
                "chapter": ch,
                "name": config.name,
                "error": "缺少数据文件",
                "log_file": None,
            })
            results["success"] = False
            if stop_on_failure:
                break
            continue

        if check_result["missing_optional"]:
            print_warning(f"Chapter {ch} 缺少部分可选依赖，将继续执行但某些功能可能不可用")

        notebook_path = PROJECT_ROOT / config.notebook_file
        chapter_output_dir = output_dir / f"chapter{ch}"

        success, error, log_file = execute_notebook(
            notebook_path,
            chapter_output_dir,
            timeout,
        )

        if success:
            results["executed"].append({
                "chapter": ch,
                "name": config.name,
                "output_file": str(log_file) if log_file else None,
            })
        else:
            results["failed"].append({
                "chapter": ch,
                "name": config.name,
                "error": error,
                "log_file": str(log_file) if log_file else None,
            })
            results["success"] = False

            if stop_on_failure:
                print_warning("是否继续执行后续 notebook? (y/n): ", end="")
                try:
                    choice = input().strip().lower()
                    if choice not in ["y", "yes"]:
                        print_info("已停止执行")
                        break
                except (EOFError, KeyboardInterrupt):
                    print("\n" + "已停止执行")
                    break

    return results


def print_summary(results: Dict, output_dir: Path) -> None:
    """打印执行摘要"""
    print_header("执行摘要")

    if results["success"]:
        print_success("所有 notebook 执行成功!")
    else:
        print_error("部分 notebook 执行失败")

    print(f"\n{Color.BOLD}执行统计:{Color.RESET}")
    print(f"  成功: {len(results['executed'])} 个")
    print(f"  失败: {len(results['failed'])} 个")
    print(f"  输出目录: {output_dir}")

    if results["executed"]:
        print(f"\n{Color.GREEN}成功的章节:{Color.RESET}")
        for item in results["executed"]:
            print(f"  ✓ Chapter {item['chapter']}: {item['name']}")
            if item["output_file"]:
                print(f"     输出: {item['output_file']}")

    if results["failed"]:
        print(f"\n{Color.RED}失败的章节:{Color.RESET}")
        for item in results["failed"]:
            print(f"  ✗ Chapter {item['chapter']}: {item['name']}")
            print(f"     错误: {item['error'][:100]}...")
            if item["log_file"]:
                print(f"     日志: {item['log_file']}")
            print(f"     重试: python run_notebooks.py --ch {item['chapter']}")


def main():
    parser = argparse.ArgumentParser(
        description="统一的 Notebook 执行入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="仅检查环境，不执行 notebook",
    )
    parser.add_argument(
        "--ch",
        type=str,
        default=None,
        help="指定要执行的章节，如 --ch 3, --ch 3-5, --ch 3,5,7",
    )
    parser.add_argument(
        "--install",
        type=str,
        default=None,
        help="安装指定章节的依赖，如 --install 3 或 --install all",
    )
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help="安装时包含可选依赖",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(OUTPUTS_DIR / "notebook_runs"),
        help=f"执行结果输出目录，默认 {OUTPUTS_DIR / 'notebook_runs'}",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="单个 notebook 的超时时间（秒），默认 600",
    )
    parser.add_argument(
        "--no-stop",
        action="store_true",
        help="失败时不停止，继续执行后续 notebook",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="列出所有可用的章节及其配置",
    )

    args = parser.parse_args()

    cprint(
        "\n╔══════════════════════════════════════════════════════════╗\n"
        "║     Scikit-Learn 机器学习教程 - 统一执行入口           ║\n"
        "╚══════════════════════════════════════════════════════════╝\n",
        Color.BOLD + Color.MAGENTA,
    )
    print(f"项目根目录: {PROJECT_ROOT}")

    if args.list:
        print_header("可用章节列表")
        for ch in NOTEBOOK_ORDER:
            config = get_chapter_config(ch)
            if config:
                print(f"\n{Color.BOLD}Chapter {config.chapter}: {config.name}{Color.RESET}")
                print(f"  描述: {config.description}")
                print(f"  Notebook: {config.notebook_file}")
                print(f"  必需依赖: {len(config.required_packages)} 个")
                print(f"  可选依赖: {len(config.optional_packages)} 个")
                print(f"  数据文件: {len(config.data_files)} 个")
                if config.data_files:
                    for df in config.data_files:
                        print(f"    - {df}")
        return

    if args.install:
        if args.install.lower() == "all":
            chapters_to_install = NOTEBOOK_ORDER
        else:
            chapters_to_install = parse_chapter_range(args.install)

        for ch in chapters_to_install:
            install_chapter_dependencies(ch, args.include_optional)
        return

    python_ok = check_python_version()
    data_ok = check_data_dir()

    if not (python_ok and data_ok):
        print_error("基础环境检查失败，请修复后再继续")
        sys.exit(1)

    if args.check:
        chapters_to_check = NOTEBOOK_ORDER
        if args.ch:
            chapters_to_check = parse_chapter_range(args.ch)

        check_results = check_multiple_chapters(chapters_to_check, verbose=True)
        print_combined_report(check_results)

        print_header("检查完成")
        if check_results["success"]:
            print_success("所有环境检查通过，可以执行 notebook")
            print_info("使用以下命令执行:")
            print_info("  python run_notebooks.py          # 执行所有章节")
            print_info("  python run_notebooks.py --ch 3   # 仅执行 Chapter 3")
        else:
            print_warning("环境检查存在问题，请修复后再执行 notebook")
            print_info("使用以下命令一键安装缺失依赖:")
            if len(chapters_to_check) > 1:
                ch_range = f"{chapters_to_check[0]}-{chapters_to_check[-1]}"
            else:
                ch_range = str(chapters_to_check[0])
            print_info(f"  python run_notebooks.py --install {ch_range}")
        sys.exit(0 if check_results["success"] else 1)

    chapters = None
    if args.ch:
        chapters = parse_chapter_range(args.ch)
        print_info(f"指定执行章节: {chapters}")

    output_dir = Path(args.output_dir).resolve()
    print_info(f"输出目录: {output_dir}")

    results = run_selected_notebooks(
        chapters or NOTEBOOK_ORDER,
        output_dir,
        args.timeout,
        stop_on_failure=not args.no_stop,
    )

    print_summary(results, output_dir)

    sys.exit(0 if results["success"] else 1)


if __name__ == "__main__":
    main()
