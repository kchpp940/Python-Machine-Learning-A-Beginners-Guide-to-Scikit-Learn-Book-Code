#!/usr/bin/env python3
"""
全章节环境检查验证脚本

功能:
1. 扫描 Chapter 4-8 的 notebook，验证首个代码单元是否为 check_env(chapter)
2. 逐章执行环境检查，验证 data/raw、models/、outputs/ 等路径
3. 统一输出检查报告，失败时显示缺失项和修复命令
"""

import json
import sys
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from setup_utils import (
    check_notebook_environment,
    get_chapter_config,
    Color,
    print_header,
    print_success,
    print_error,
    print_warning,
    print_info,
    cprint,
)

CHAPTER_NOTEBOOKS = {
    4: "CHAPTER 4 SUPERVISED LEARNING .ipynb",
    5: "CHAPTER 5 UNSUPERVISED LEARNING.ipynb",
    6: "CHAPTER 6 DEEP LEARNING.ipynb",
    7: "CHAPTER 7 MODEL SELECTION AND EVALUATION .ipynb",
    8: "CHAPTER 8 THE POWER OF COMBINING ENSEMBLE LEARNING METHODS.ipynb",
}

CHAPTER_NAMES = {
    4: "监督学习 (Supervised Learning)",
    5: "无监督学习 (Unsupervised Learning)",
    6: "深度学习 (Deep Learning)",
    7: "模型选择与评估 (Model Selection and Evaluation)",
    8: "集成学习 (Ensemble Learning)",
}


def check_notebook_env_cell(chapter: int, notebook_path: Path) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    检查 notebook 的首个代码单元是否为 check_env(chapter)

    返回:
        (是否符合要求, 发现的代码, 错误信息)
    """
    if not notebook_path.exists():
        return False, None, f"Notebook 文件不存在: {notebook_path}"

    try:
        with open(notebook_path, "r", encoding="utf-8") as f:
            nb = json.load(f)

        # 查找第一个代码单元格
        first_code_cell = None
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                first_code_cell = cell
                break

        if not first_code_cell:
            return False, None, "未找到代码单元格"

        code = "\n".join(first_code_cell["source"]).strip()

        # 检查是否包含 check_env(chapter) 调用
        pattern = rf"check_env\s*\(\s*{chapter}\s*\)"
        if not re.search(pattern, code):
            return False, code, f"首个代码单元不是 check_env({chapter})"

        # 检查是否包含 from setup_utils import check_env
        if "from setup_utils import check_env" not in code:
            return False, code, "缺少 from setup_utils import check_env"

        return True, code, None

    except Exception as e:
        return False, None, f"解析 notebook 失败: {e}"


def run_chapter_check(chapter: int) -> Dict:
    """
    运行单个章节的完整检查

    返回:
        包含所有检查结果的字典
    """
    notebook_path = PROJECT_ROOT / CHAPTER_NOTEBOOKS[chapter]

    result = {
        "chapter": chapter,
        "name": CHAPTER_NAMES[chapter],
        "notebook_path": notebook_path,
        "notebook_ok": False,
        "notebook_code": None,
        "notebook_error": None,
        "env_check": None,
        "env_ok": False,
        "all_ok": False,
    }

    # 1. 检查 notebook 代码单元
    nb_ok, nb_code, nb_error = check_notebook_env_cell(chapter, notebook_path)
    result["notebook_ok"] = nb_ok
    result["notebook_code"] = nb_code
    result["notebook_error"] = nb_error

    # 2. 运行环境检查
    try:
        env_result = check_notebook_environment(
            chapter=chapter,
            raise_on_error=False,
            verbose=False,
        )
        result["env_check"] = env_result
        result["env_ok"] = env_result["success"]
    except Exception as e:
        result["env_check"] = {"success": False, "error": str(e)}
        result["env_ok"] = False

    result["all_ok"] = result["notebook_ok"] and result["env_ok"]
    return result


def print_chapter_result(result: Dict) -> None:
    """打印单个章节的检查结果"""
    chapter = result["chapter"]
    status = "✓ 通过" if result["all_ok"] else "✗ 失败"
    status_color = Color.GREEN if result["all_ok"] else Color.RED

    print(f"\n{Color.BOLD}Chapter {chapter}: {result['name']}{Color.RESET}")
    print("-" * 60)
    print(f"  Notebook 检查: {status_color}{'✓ 通过' if result['notebook_ok'] else '✗ 失败'}{Color.RESET}")

    if not result["notebook_ok"]:
        if result["notebook_error"]:
            print_error(f"    错误: {result['notebook_error']}")
        if result["notebook_code"]:
            print_warning(f"    当前代码: {result['notebook_code'][:100]}...")
        print_info(f"    期望: from setup_utils import check_env; check_env({chapter})")

    print(f"  环境检查:   {status_color}{'✓ 通过' if result['env_ok'] else '✗ 失败'}{Color.RESET}")

    if result["env_check"] and not result["env_ok"]:
        env = result["env_check"]
        missing = env.get("missing", {})

        if missing.get("required_packages"):
            print_error(f"    缺失 {len(missing['required_packages'])} 个必需依赖")
            for pkg in missing["required_packages"]:
                print(f"      - {pkg.name}{pkg.version or ''}")

        if missing.get("data_files"):
            print_error(f"    缺失 {len(missing['data_files'])} 个数据文件")
            for f in missing["data_files"]:
                print(f"      - {f}")

        if missing.get("outputs_dir"):
            print_error(f"    缺失 {len(missing['outputs_dir'])} 个输出目录")
            for d in missing["outputs_dir"]:
                print(f"      - {d}")

        if missing.get("custom_modules"):
            print_error(f"    缺失 {len(missing['custom_modules'])} 个自定义模块")
            for m in missing["custom_modules"]:
                print(f"      - src.{m}")

        if missing.get("optional_packages"):
            print_warning(f"    缺失 {len(missing['optional_packages'])} 个可选依赖 (不影响基础功能)")

        if missing.get("model_files"):
            print_warning(f"    缺失 {len(missing['model_files'])} 个模型文件 (将在训练时生成)")

        if env.get("fix_commands"):
            print_info(f"    修复命令:")
            for cmd in env["fix_commands"]:
                print(f"      {Color.CYAN}{cmd}{Color.RESET}")

        if missing.get("outputs_dir"):
            print_info(f"    创建目录: {Color.CYAN}mkdir -p outputs/predictions outputs/visualizations{Color.RESET}")


def print_summary(all_results: List[Dict]) -> None:
    """打印汇总报告"""
    print_header("全章节检查汇总")

    total = len(all_results)
    passed = sum(1 for r in all_results if r["all_ok"])
    nb_passed = sum(1 for r in all_results if r["notebook_ok"])
    env_passed = sum(1 for r in all_results if r["env_ok"])

    print(f"\n{Color.BOLD}统计信息:{Color.RESET}")
    print(f"  总章节数: {total}")
    print(f"  全部通过: {passed}/{total}")
    print(f"  Notebook 检查通过: {nb_passed}/{total}")
    print(f"  环境检查通过: {env_passed}/{total}")

    print(f"\n{Color.BOLD}各章节状态:{Color.RESET}")
    for r in sorted(all_results, key=lambda x: x["chapter"]):
        chapter = r["chapter"]
        nb_status = "✓" if r["notebook_ok"] else "✗"
        env_status = "✓" if r["env_ok"] else "✗"
        all_status = f"{Color.GREEN}✓ 通过{Color.RESET}" if r["all_ok"] else f"{Color.RED}✗ 失败{Color.RESET}"
        print(f"  Chapter {chapter:2d}: Notebook={nb_status} 环境={env_status} → {all_status}")

    if passed == total:
        print(f"\n{Color.GREEN}{Color.BOLD}✅ 所有章节检查通过！{Color.RESET}")
    else:
        failed = [r for r in all_results if not r["all_ok"]]
        print(f"\n{Color.RED}{Color.BOLD}❌ {len(failed)} 个章节检查未通过{Color.RESET}")

        # 收集所有缺失项
        all_missing_required = []
        all_missing_data = []
        all_missing_outputs = []
        all_missing_modules = []
        all_fix_commands = []
        notebooks_to_fix = []

        for r in failed:
            chapter = r["chapter"]
            if not r["notebook_ok"]:
                notebooks_to_fix.append(chapter)

            if r["env_check"]:
                missing = r["env_check"].get("missing", {})
                all_missing_required.extend(missing.get("required_packages", []))
                all_missing_data.extend(missing.get("data_files", []))
                all_missing_outputs.extend(missing.get("outputs_dir", []))
                all_missing_modules.extend(missing.get("custom_modules", []))
                all_fix_commands.extend(r["env_check"].get("fix_commands", []))

        if notebooks_to_fix:
            print(f"\n{Color.BOLD}📝 需要修复 Notebook 的章节:{Color.RESET}")
            for ch in notebooks_to_fix:
                print(f"  - Chapter {ch}: 将首个代码单元改为:")
                print(f"    {Color.CYAN}from setup_utils import check_env; check_env({ch}){Color.RESET}")

        if all_missing_required:
            print(f"\n{Color.BOLD}📦 需要安装的必需依赖:{Color.RESET}")
            seen = set()
            for pkg in all_missing_required:
                key = pkg.name
                if key not in seen:
                    seen.add(key)
                    print(f"  - {pkg.name}{pkg.version or ''}")

        if all_fix_commands:
            print(f"\n{Color.BOLD}🔧 一键安装命令:{Color.RESET}")
            # 去重合并
            all_pkgs = []
            seen = set()
            for cmd in all_fix_commands:
                # 提取包名
                parts = cmd.replace("pip install ", "").split()
                for pkg in parts:
                    if pkg not in seen:
                        seen.add(pkg)
                        all_pkgs.append(pkg)
            if all_pkgs:
                print(f"  {Color.CYAN}pip install {' '.join(all_pkgs)}{Color.RESET}")

        if all_missing_data:
            print(f"\n{Color.BOLD}📁 缺失的数据文件:{Color.RESET}")
            seen = set()
            for f in all_missing_data:
                if f not in seen:
                    seen.add(f)
                    print(f"  - {f}")
            print_info("  请确保 data/raw 目录存在并包含上述文件")

        if all_missing_outputs:
            print(f"\n{Color.BOLD}📂 缺失的输出目录:{Color.RESET}")
            seen = set()
            for d in all_missing_outputs:
                if d not in seen:
                    seen.add(d)
                    print(f"  - {d}")
            print_info(f"  修复命令: {Color.CYAN}mkdir -p outputs/predictions outputs/visualizations{Color.RESET}")

        if all_missing_modules:
            print(f"\n{Color.BOLD}🧩 缺失的自定义模块:{Color.RESET}")
            seen = set()
            for m in all_missing_modules:
                if m not in seen:
                    seen.add(m)
                    print(f"  - src.{m}")
            print_info("  请检查 src 目录结构是否完整")


def main():
    cprint(
        "\n╔══════════════════════════════════════════════════════════╗\n"
        "║     Scikit-Learn 教程 - 全章节环境检查验证              ║\n"
        "╚══════════════════════════════════════════════════════════╝\n",
        Color.BOLD + Color.MAGENTA,
    )
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"检查章节: {list(CHAPTER_NOTEBOOKS.keys())}")

    all_results = []

    for chapter in sorted(CHAPTER_NOTEBOOKS.keys()):
        print()
        print_info(f"正在检查 Chapter {chapter}...")
        result = run_chapter_check(chapter)
        all_results.append(result)
        print_chapter_result(result)

    print_summary(all_results)

    # 返回退出码
    all_passed = all(r["all_ok"] for r in all_results)
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
