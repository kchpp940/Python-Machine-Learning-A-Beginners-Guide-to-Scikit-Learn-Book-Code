"""
setup_utils - 环境设置与依赖检查工具
=====================================
提供统一的依赖检查、可选依赖导入、数据文件验证等功能。

主要功能:
- require_optional(): 优雅地处理可选依赖
- check_chapter_requirements(): 检查指定章节的依赖
- verify_data_files(): 验证数据文件是否存在
- get_install_command(): 生成安装命令
"""

import os
import sys
import importlib
import warnings
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass, field

PROJECT_ROOT = Path(__file__).parent.resolve()


@dataclass
class PackageInfo:
    """包信息"""
    name: str
    import_name: str
    required: bool = False
    version: Optional[str] = None
    description: str = ""
    installed: bool = False
    installed_version: Optional[str] = None


@dataclass
class ChapterConfig:
    """章节配置"""
    chapter: int
    name: str
    notebook_file: str
    description: str
    requirements_file: str
    min_python_version: Tuple[int, int] = (3, 8)
    required_packages: List[PackageInfo] = field(default_factory=list)
    optional_packages: List[PackageInfo] = field(default_factory=list)
    data_files: List[str] = field(default_factory=list)
    model_files: List[str] = field(default_factory=list)
    custom_modules: List[str] = field(default_factory=list)


class Color:
    """终端颜色"""
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    BOLD = "\033[1m"
    RESET = "\033[0m"


class OptionalDependencyMissing(ImportError):
    """可选依赖缺失异常"""
    pass


def cprint(text: str, color: str = "") -> None:
    """带颜色的打印"""
    if color and sys.stdout.isatty():
        print(f"{color}{text}{Color.RESET}")
    else:
        print(text)


def print_header(text: str) -> None:
    """打印标题"""
    width = 60
    print()
    cprint("=" * width, Color.BOLD + Color.CYAN)
    cprint(f"  {text}", Color.BOLD + Color.CYAN)
    cprint("=" * width, Color.BOLD + Color.CYAN)
    print()


def print_success(text: str) -> None:
    cprint(f"✓ {text}", Color.GREEN)


def print_error(text: str) -> None:
    cprint(f"✗ {text}", Color.RED)


def print_warning(text: str) -> None:
    cprint(f"⚠ {text}", Color.YELLOW)


def print_info(text: str) -> None:
    cprint(f"ℹ {text}", Color.BLUE)


def require_optional(
    import_name: str,
    package_name: Optional[str] = None,
    version: Optional[str] = None,
    description: str = "",
    raise_error: bool = False,
) -> Optional[object]:
    """
    优雅地导入可选依赖。

    参数:
        import_name: 导入时使用的模块名 (如 'sklearn', 'pandas')
        package_name: pip 安装时的包名 (如 'scikit-learn')，如果为 None 则使用 import_name
        version: 版本要求 (如 '>=1.0.0')
        description: 包的描述信息
        raise_error: 如果导入失败是否抛出异常

    返回:
        成功时返回模块对象，失败时返回 None

    示例:
        >>> xgboost = require_optional('xgboost', description='Gradient boosting library')
        >>> if xgboost is not None:
        ...     model = xgboost.XGBClassifier()
    """
    if package_name is None:
        package_name = import_name

    try:
        module = importlib.import_module(import_name)

        if version:
            installed_version = getattr(module, "__version__", "unknown")
            if not _check_version(installed_version, version):
                msg = (
                    f"可选依赖 '{import_name}' 版本不满足要求。"
                    f"已安装: {installed_version}, 需要: {version}"
                )
                if raise_error:
                    raise OptionalDependencyMissing(msg)
                warnings.warn(msg)

        return module

    except ImportError:
        msg = (
            f"可选依赖 '{import_name}' 未安装。"
            f"{description}\n"
            f"安装命令: pip install {package_name}"
            f"{f'=={version}' if version and not version.startswith(('>', '<', '=')) else ''}"
        )
        if raise_error:
            raise OptionalDependencyMissing(msg)
        warnings.warn(msg)
        return None


def _check_version(installed: str, required: str) -> bool:
    """简单的版本检查"""
    try:
        from packaging import version
        return version.parse(installed) >= version.parse(required.lstrip(">="))
    except ImportError:
        return True


def check_package(package_name: str, import_name: str) -> Tuple[bool, Optional[str]]:
    """检查包是否安装，返回 (是否安装, 版本号)"""
    try:
        module = __import__(import_name)
        version = getattr(module, "__version__", "unknown")
        return True, version
    except ImportError:
        return False, None


def parse_requirements_file(file_path: Path) -> Tuple[List[PackageInfo], List[PackageInfo]]:
    """
    解析 requirements 文件，区分必需和可选依赖。

    返回:
        (必需包列表, 可选包列表)
    """
    required = []
    optional = []
    current_section = "required"

    if not file_path.exists():
        return required, optional

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                if "可选依赖" in line or "optional" in line.lower():
                    current_section = "optional"
                elif "必需依赖" in line or "required" in line.lower():
                    current_section = "required"
                continue

            parts = line.split("#", 1)
            package_spec = parts[0].strip()
            description = parts[1].strip() if len(parts) > 1 else ""

            if not package_spec:
                continue

            name = package_spec.split(">=")[0].split("==")[0].split("<")[0].split(">")[0]
            import_name = _get_import_name(name)

            pkg_info = PackageInfo(
                name=name,
                import_name=import_name,
                required=(current_section == "required"),
                version=package_spec[len(name):] if len(package_spec) > len(name) else None,
                description=description,
            )

            if current_section == "required":
                required.append(pkg_info)
            else:
                optional.append(pkg_info)

    return required, optional


def _get_import_name(package_name: str) -> str:
    """将包名映射为导入名"""
    mapping = {
        "scikit-learn": "sklearn",
        "scikit-image": "skimage",
        "opencv-contrib-python-headless": "cv2",
        "opencv-python": "cv2",
        "torchvision": "torchvision",
        "bayesian-optimization": "bayes_opt",
    }
    return mapping.get(package_name, package_name.replace("-", "_"))


def get_chapter_config(chapter: int) -> Optional[ChapterConfig]:
    """获取指定章节的配置"""
    configs = {
        3: ChapterConfig(
            chapter=3,
            name="数据准备",
            notebook_file="CHAPTER 3 DATA PREPARATION .ipynb",
            description="数据清洗、特征工程、数据缩放",
            requirements_file="requirements-chapter3.txt",
            data_files=[
                "data/raw/example_data.csv",
                "data/raw/example_missing_data.csv",
                "data/raw/house-prices.csv",
            ],
            custom_modules=["chapter3_data"],
        ),
        4: ChapterConfig(
            chapter=4,
            name="监督学习",
            notebook_file="CHAPTER 4 SUPERVISED LEARNING .ipynb",
            description="回归、分类、决策树、随机森林",
            requirements_file="requirements-chapter4.txt",
            data_files=[
                "data/raw/example_data.csv",
                "data/raw/house-prices.csv",
            ],
            model_files=[
                "models/model.pkl",
            ],
            custom_modules=["data_loader", "model_workflow", "model_utils", "prediction_service"],
        ),
        5: ChapterConfig(
            chapter=5,
            name="无监督学习",
            notebook_file="CHAPTER 5 UNSUPERVISED LEARNING.ipynb",
            description="聚类、降维、异常检测",
            requirements_file="requirements-chapter5.txt",
            data_files=[
                "data/raw/example_data.csv",
            ],
            model_files=[],
            custom_modules=[],
        ),
        6: ChapterConfig(
            chapter=6,
            name="深度学习",
            notebook_file="CHAPTER 6 DEEP LEARNING.ipynb",
            description="神经网络、CNN、RNN、迁移学习",
            requirements_file="requirements-chapter6.txt",
            data_files=[],
            model_files=[],
            custom_modules=[],
        ),
        7: ChapterConfig(
            chapter=7,
            name="模型选择与评估",
            notebook_file="CHAPTER 7 MODEL SELECTION AND EVALUATION .ipynb",
            description="交叉验证、超参数调优、模型评估",
            requirements_file="requirements-chapter7.txt",
            data_files=[
                "data/raw/example_data.csv",
                "data/raw/house-prices.csv",
            ],
            model_files=[
                "models/ch7_random_forest.pkl",
                "models/random_forest.joblib",
                "models/model.pkl",
            ],
            custom_modules=["model_utils"],
        ),
        8: ChapterConfig(
            chapter=8,
            name="集成学习",
            notebook_file="CHAPTER 8 THE POWER OF COMBINING ENSEMBLE LEARNING METHODS.ipynb",
            description="Bagging、Boosting、Stacking、XGBoost、LightGBM",
            requirements_file="requirements-chapter8.txt",
            data_files=[
                "data/raw/example_data.csv",
                "data/raw/house-prices.csv",
            ],
            model_files=[
                "models/model.pkl",
            ],
            custom_modules=["model_service", "model_utils"],
        ),
    }

    config = configs.get(chapter)
    if config:
        req_file = PROJECT_ROOT / config.requirements_file
        config.required_packages, config.optional_packages = parse_requirements_file(req_file)
    return config


def check_chapter_requirements(chapter: int) -> Dict:
    """
    检查指定章节的所有依赖。

    返回:
        包含检查结果的字典
    """
    config = get_chapter_config(chapter)
    if not config:
        return {"success": False, "error": f"未知章节: {chapter}"}

    print_header(f"Chapter {chapter}: {config.name} - 依赖检查")

    results = {
        "config": config,
        "required_ok": True,
        "optional_ok": True,
        "data_ok": True,
        "notebook_ok": False,
        "missing_required": [],
        "missing_optional": [],
        "missing_data": [],
    }

    print_info("必需依赖:")
    for pkg in config.required_packages:
        installed, version = check_package(pkg.name, pkg.import_name)
        pkg.installed = installed
        pkg.installed_version = version
        if installed:
            print_success(f"{pkg.name:25s} - 已安装 ({version})")
        else:
            print_error(f"{pkg.name:25s} - 未安装")
            print_info(f"  安装: pip install {pkg.name}{pkg.version or ''}")
            results["missing_required"].append(pkg)
            results["required_ok"] = False

    if config.optional_packages:
        print(f"\n{Color.MAGENTA}可选依赖:{Color.RESET}")
        for pkg in config.optional_packages:
            installed, version = check_package(pkg.name, pkg.import_name)
            pkg.installed = installed
            pkg.installed_version = version
            if installed:
                print_success(f"{pkg.name:25s} - 已安装 ({version}) - {pkg.description}")
            else:
                print_warning(f"{pkg.name:25s} - 未安装 - {pkg.description}")
                print_info(f"  安装: pip install {pkg.name}{pkg.version or ''}")
                results["missing_optional"].append(pkg)
                results["optional_ok"] = False

    print(f"\n{Color.MAGENTA}数据文件:{Color.RESET}")
    for data_file in config.data_files:
        file_path = PROJECT_ROOT / data_file
        if file_path.exists():
            size = file_path.stat().st_size
            print_success(f"{data_file:40s} - 存在 ({size:,} 字节)")
        else:
            print_error(f"{data_file:40s} - 不存在")
            results["missing_data"].append(data_file)
            results["data_ok"] = False

    print(f"\n{Color.MAGENTA}Notebook 文件:{Color.RESET}")
    notebook_path = PROJECT_ROOT / config.notebook_file
    if notebook_path.exists():
        print_success(f"{config.notebook_file} - 存在")
        results["notebook_ok"] = True
    else:
        print_error(f"{config.notebook_file} - 不存在")
        results["notebook_ok"] = False

    results["success"] = results["required_ok"] and results["data_ok"] and results["notebook_ok"]
    return results


def verify_data_files(data_files: List[str]) -> Tuple[bool, List[str], List[Dict]]:
    """
    验证数据文件是否存在。

    返回:
        (是否全部存在, 缺失的文件列表, 文件详情列表)
    """
    missing = []
    details = []

    for data_file in data_files:
        file_path = PROJECT_ROOT / data_file
        exists = file_path.exists()
        size = file_path.stat().st_size if exists else 0

        details.append({
            "path": data_file,
            "exists": exists,
            "size": size,
        })

        if not exists:
            missing.append(data_file)

    return len(missing) == 0, missing, details


def get_install_command(packages: List[Union[str, PackageInfo]]) -> str:
    """生成安装命令"""
    pkg_names = []
    for pkg in packages:
        if isinstance(pkg, PackageInfo):
            name = pkg.name
            if pkg.version:
                name += pkg.version
            pkg_names.append(name)
        else:
            pkg_names.append(pkg)
    return f"pip install {' '.join(pkg_names)}"


def get_chapter_install_commands(chapter: int) -> Dict[str, str]:
    """获取指定章节的安装命令"""
    config = get_chapter_config(chapter)
    if not config:
        return {}

    commands = {}
    if config.required_packages:
        commands["required"] = get_install_command(config.required_packages)
    if config.optional_packages:
        commands["optional"] = get_install_command(config.optional_packages)
    return commands


def check_multiple_chapters(chapters: List[int], verbose: bool = True) -> Dict:
    """
    批量检查多个章节的依赖，生成统一的缺失报告。

    参数:
        chapters: 章节列表，如 [3, 4, 5]
        verbose: 是否打印详细过程

    返回:
        包含所有章节检查结果的汇总字典
    """
    if verbose:
        print_header(f"批量检查章节: {chapters}")

    all_results = {
        "chapters": {},
        "all_missing_required": [],
        "all_missing_optional": [],
        "all_missing_data": [],
        "all_missing_notebooks": [],
        "success": True,
    }

    seen_required = set()
    seen_optional = set()
    seen_data = set()

    for ch in chapters:
        if verbose:
            print(f"\n{Color.BOLD}检查 Chapter {ch}{Color.RESET}")
            print("-" * 40)

        result = check_chapter_requirements(ch)
        all_results["chapters"][ch] = result

        if not result["success"]:
            all_results["success"] = False

        for pkg in result["missing_required"]:
            key = f"{pkg.name}{pkg.version or ''}"
            if key not in seen_required:
                seen_required.add(key)
                all_results["all_missing_required"].append(pkg)

        for pkg in result["missing_optional"]:
            key = f"{pkg.name}{pkg.version or ''}"
            if key not in seen_optional:
                seen_optional.add(key)
                all_results["all_missing_optional"].append(pkg)

        for data_file in result["missing_data"]:
            if data_file not in seen_data:
                seen_data.add(data_file)
                all_results["all_missing_data"].append(data_file)

        if not result["notebook_ok"]:
            all_results["all_missing_notebooks"].append(result["config"].notebook_file)

    return all_results


def print_combined_report(results: Dict) -> None:
    """打印统一的缺失报告"""
    print_header("检查汇总报告")

    if results["success"]:
        print_success("所有章节检查通过！")
        return

    has_missing = False

    if results["all_missing_required"]:
        has_missing = True
        print(f"\n{Color.BOLD}{Color.RED}❌ 缺失的必需依赖:{Color.RESET}")
        for pkg in results["all_missing_required"]:
            desc = f" - {pkg.description}" if pkg.description else ""
            print(f"  • {pkg.name}{pkg.version or ''}{desc}")

        cmd = get_install_command(results["all_missing_required"])
        print(f"\n{Color.BOLD}📦 一键安装所有必需依赖:{Color.RESET}")
        print(f"  {Color.CYAN}{cmd}{Color.RESET}")

    if results["all_missing_optional"]:
        has_missing = True
        print(f"\n{Color.BOLD}{Color.YELLOW}⚠️  缺失的可选依赖:{Color.RESET}")
        for pkg in results["all_missing_optional"]:
            desc = f" - {pkg.description}" if pkg.description else ""
            print(f"  • {pkg.name}{pkg.version or ''}{desc}")

        cmd = get_install_command(results["all_missing_optional"])
        print(f"\n{Color.BOLD}📦 一键安装所有可选依赖:{Color.RESET}")
        print(f"  {Color.CYAN}{cmd}{Color.RESET}")

    if results["all_missing_data"]:
        has_missing = True
        print(f"\n{Color.BOLD}{Color.RED}❌ 缺失的数据文件:{Color.RESET}")
        for data_file in results["all_missing_data"]:
            print(f"  • {data_file}")
        print_info("请确保 DATA 目录存在并包含上述文件")

    if results["all_missing_notebooks"]:
        has_missing = True
        print(f"\n{Color.BOLD}{Color.RED}❌ 缺失的 Notebook 文件:{Color.RESET}")
        for nb_file in results["all_missing_notebooks"]:
            print(f"  • {nb_file}")

    if has_missing:
        print(f"\n{Color.BOLD}🔧 快速修复命令:{Color.RESET}")
        chapters = sorted(results["chapters"].keys())
        if len(chapters) > 1:
            ch_range = f"{chapters[0]}-{chapters[-1]}"
        else:
            ch_range = str(chapters[0])
        print(f"  {Color.CYAN}python run_notebooks.py --install {ch_range}{Color.RESET}")
        if results["all_missing_optional"]:
            print(f"  {Color.CYAN}python run_notebooks.py --install {ch_range} --include-optional{Color.RESET}")

    print(f"\n{Color.BOLD}📋 各章节状态:{Color.RESET}")
    for ch, result in sorted(results["chapters"].items()):
        status = f"{Color.GREEN}✓ 通过{Color.RESET}" if result["success"] else f"{Color.RED}✗ 失败{Color.RESET}"
        issues = []
        if result["missing_required"]:
            issues.append(f"缺{len(result['missing_required'])}个必需包")
        if result["missing_optional"]:
            issues.append(f"缺{len(result['missing_optional'])}个可选包")
        if result["missing_data"]:
            issues.append(f"缺{len(result['missing_data'])}个数据文件")
        if not result["notebook_ok"]:
            issues.append("Notebook不存在")

        issue_str = f" ({', '.join(issues)})" if issues else ""
        print(f"  Chapter {ch:2d}: {status}{issue_str}")


def check_python_version(min_version: Tuple[int, int] = (3, 8)) -> Dict:
    """
    检查 Python 版本是否符合要求。

    参数:
        min_version: 最低要求的版本 (major, minor)

    返回:
        包含检查结果的字典
    """
    version = sys.version_info
    current = (version.major, version.minor, version.micro)
    meets_requirement = (version.major, version.minor) >= min_version

    result = {
        "success": meets_requirement,
        "current": f"{version.major}.{version.minor}.{version.micro}",
        "required": f">= {min_version[0]}.{min_version[1]}",
        "error": None,
    }

    if not meets_requirement:
        result["error"] = (
            f"Python 版本过低，需要 {min_version[0]}.{min_version[1]}+，"
            f"当前为 {version.major}.{version.minor}"
        )

    return result


def check_model_files(model_files: List[str]) -> Tuple[bool, List[str], List[Dict]]:
    """
    检查模型文件是否存在。

    参数:
        model_files: 模型文件路径列表（相对 PROJECT_ROOT）

    返回:
        (是否全部存在, 缺失的文件列表, 文件详情列表)
    """
    missing = []
    details = []

    for model_file in model_files:
        file_path = PROJECT_ROOT / model_file
        exists = file_path.exists()
        size = file_path.stat().st_size if exists else 0

        details.append({
            "path": model_file,
            "exists": exists,
            "size": size,
        })

        if not exists:
            missing.append(model_file)

    return len(missing) == 0, missing, details


def check_src_modules(custom_modules: List[str]) -> Tuple[bool, List[str], List[Dict]]:
    """
    检查 src 目录下的自定义模块是否可导入。

    参数:
        custom_modules: 模块名列表

    返回:
        (是否全部可导入, 缺失的模块列表, 模块详情列表)
    """
    missing = []
    details = []

    for module_name in custom_modules:
        try:
            importlib.import_module(f"src.{module_name}")
            details.append({"name": module_name, "importable": True})
        except ImportError as e:
            details.append({"name": module_name, "importable": False, "error": str(e)})
            missing.append(module_name)

    return len(missing) == 0, missing, details


def _ensure_project_path() -> None:
    """确保项目根目录在 Python 路径中"""
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def check_outputs_dir() -> Dict:
    """
    检查 outputs 目录结构是否完整。

    返回:
        包含检查结果的字典
    """
    required_dirs = [
        "outputs",
        "outputs/predictions",
        "outputs/visualizations",
    ]

    results = {
        "ok": True,
        "dirs": [],
        "missing": [],
    }

    for dir_path in required_dirs:
        full_path = PROJECT_ROOT / dir_path
        exists = full_path.exists() and full_path.is_dir()
        results["dirs"].append({"path": dir_path, "exists": exists})
        if not exists:
            results["missing"].append(dir_path)
            results["ok"] = False

    return results


def check_notebook_environment(
    chapter: int,
    raise_on_error: bool = False,
    verbose: bool = True,
) -> Dict:
    """
    为 Notebook 设计的统一环境检查入口。

    检查内容:
    1. Python 版本
    2. 必需依赖包
    3. 可选依赖包
    4. 数据文件 (data/raw/)
    5. 模型文件 (models/)
    6. 输出目录 (outputs/)
    7. 自定义模块

    参数:
        chapter: 章节号 (4-8)
        raise_on_error: 检查失败时是否抛出异常
        verbose: 是否打印详细信息

    返回:
        包含所有检查结果的字典

    示例:
        在 Notebook 开头添加:
        ```python
        from setup_utils import check_env
        check_env(4)
        ```
    """
    _ensure_project_path()

    config = get_chapter_config(chapter)
    if not config:
        msg = f"未知章节: {chapter}"
        if raise_on_error:
            raise ValueError(msg)
        return {"success": False, "error": msg}

    if verbose:
        print_header(f"Chapter {chapter}: {config.name} - 环境检查")
        print_info(f"项目根目录: {PROJECT_ROOT}")
        print()

    results = {
        "config": config,
        "success": True,
        "python_version": None,
        "required_packages": None,
        "optional_packages": None,
        "data_files": None,
        "model_files": None,
        "outputs_dir": None,
        "custom_modules": None,
        "missing": {
            "required_packages": [],
            "optional_packages": [],
            "data_files": [],
            "model_files": [],
            "outputs_dir": [],
            "custom_modules": [],
        },
        "fix_commands": [],
    }

    py_result = check_python_version(config.min_python_version)
    results["python_version"] = py_result
    if verbose:
        print_info(f"Python 版本: {py_result['current']} (需要 {py_result['required']})")
        if py_result["success"]:
            print_success("Python 版本符合要求")
        else:
            print_error(f"Python 版本不符合要求: {py_result['error']}")
            print_info("请升级 Python 版本后再继续")
            results["success"] = False

    if verbose:
        print(f"\n{Color.BOLD}📦 必需依赖:{Color.RESET}")
    req_ok = True
    for pkg in config.required_packages:
        installed, version = check_package(pkg.name, pkg.import_name)
        pkg.installed = installed
        pkg.installed_version = version
        if installed:
            if verbose:
                print_success(f"  ✓ {pkg.name:25s} - 已安装 ({version})")
        else:
            if verbose:
                print_error(f"  ✗ {pkg.name:25s} - 未安装")
                print_info(f"      安装: pip install {pkg.name}{pkg.version or ''}")
            results["missing"]["required_packages"].append(pkg)
            req_ok = False
    results["required_packages"] = {"ok": req_ok, "packages": config.required_packages}
    if not req_ok:
        results["success"] = False
        results["fix_commands"].append(get_install_command(results["missing"]["required_packages"]))

    if config.optional_packages:
        if verbose:
            print(f"\n{Color.BOLD}🔧 可选依赖:{Color.RESET}")
        opt_ok = True
        for pkg in config.optional_packages:
            installed, version = check_package(pkg.name, pkg.import_name)
            pkg.installed = installed
            pkg.installed_version = version
            if installed:
                if verbose:
                    print_success(f"  ✓ {pkg.name:25s} - 已安装 ({version}) - {pkg.description}")
            else:
                if verbose:
                    print_warning(f"  ⚠ {pkg.name:25s} - 未安装 - {pkg.description}")
                    print_info(f"      安装: pip install {pkg.name}{pkg.version or ''}")
                results["missing"]["optional_packages"].append(pkg)
                opt_ok = False
        results["optional_packages"] = {"ok": opt_ok, "packages": config.optional_packages}

    if verbose:
        print(f"\n{Color.BOLD}📁 数据文件:{Color.RESET}")
    data_ok, missing_data, data_details = verify_data_files(config.data_files)
    results["data_files"] = {"ok": data_ok, "files": data_details}
    for detail in data_details:
        if detail["exists"]:
            if verbose:
                print_success(f"  ✓ {detail['path']:40s} - 存在 ({detail['size']:,} 字节)")
        else:
            if verbose:
                print_error(f"  ✗ {detail['path']:40s} - 不存在")
    if not data_ok:
        results["missing"]["data_files"] = missing_data
        results["success"] = False

    if config.model_files:
        if verbose:
            print(f"\n{Color.BOLD}🤖 模型文件:{Color.RESET}")
        model_ok, missing_models, model_details = check_model_files(config.model_files)
        results["model_files"] = {"ok": model_ok, "files": model_details}
        for detail in model_details:
            if detail["exists"]:
                if verbose:
                    print_success(f"  ✓ {detail['path']:40s} - 存在 ({detail['size']:,} 字节)")
            else:
                if verbose:
                    print_warning(f"  ⚠ {detail['path']:40s} - 不存在 (将在训练时生成)")
        if not model_ok:
            results["missing"]["model_files"] = missing_models

    if verbose:
        print(f"\n{Color.BOLD}📂 输出目录:{Color.RESET}")
    outputs_result = check_outputs_dir()
    results["outputs_dir"] = outputs_result
    for detail in outputs_result["dirs"]:
        if detail["exists"]:
            if verbose:
                print_success(f"  ✓ {detail['path']:40s} - 存在")
        else:
            if verbose:
                print_error(f"  ✗ {detail['path']:40s} - 不存在")
    if not outputs_result["ok"]:
        results["missing"]["outputs_dir"] = outputs_result["missing"]
        results["success"] = False

    if config.custom_modules:
        if verbose:
            print(f"\n{Color.BOLD}🧩 自定义模块:{Color.RESET}")
        mod_ok, missing_mods, mod_details = check_src_modules(config.custom_modules)
        results["custom_modules"] = {"ok": mod_ok, "modules": mod_details}
        for detail in mod_details:
            if detail["importable"]:
                if verbose:
                    print_success(f"  ✓ src.{detail['name']:30s} - 可导入")
            else:
                if verbose:
                    print_error(f"  ✗ src.{detail['name']:30s} - 导入失败")
        if not mod_ok:
            results["missing"]["custom_modules"] = missing_mods
            results["success"] = False

    if verbose:
        print()
        if results["success"]:
            print_success("✅ 所有必需环境检查通过！")
            if results["missing"]["optional_packages"] or results["missing"]["model_files"]:
                print_warning("⚠  部分可选依赖/模型文件缺失，不影响基础功能")
            print()
        else:
            print_error("❌ 环境检查存在问题，请修复后再继续：")
            if results["fix_commands"]:
                print(f"\n{Color.BOLD}📦 快速安装命令:{Color.RESET}")
                for cmd in results["fix_commands"]:
                    print(f"  {Color.CYAN}{cmd}{Color.RESET}")
            if results["missing"]["data_files"]:
                print(f"\n{Color.BOLD}📁 缺失的数据文件:{Color.RESET}")
                for f in results["missing"]["data_files"]:
                    print(f"  - {f}")
                print_info("请确保 data/raw 目录存在并包含上述文件")
            if results["missing"]["outputs_dir"]:
                print(f"\n{Color.BOLD}📂 缺失的输出目录:{Color.RESET}")
                for d in results["missing"]["outputs_dir"]:
                    print(f"  - {d}")
                print_info("请运行以下命令创建目录: mkdir -p outputs/predictions outputs/visualizations")
            if results["missing"]["custom_modules"]:
                print(f"\n{Color.BOLD}🧩 缺失的自定义模块:{Color.RESET}")
                for m in results["missing"]["custom_modules"]:
                    print(f"  - src.{m}")
                print_info("请检查 src 目录结构是否完整")
            print()

    if raise_on_error and not results["success"]:
        missing_parts = []
        if results["missing"]["required_packages"]:
            missing_parts.append(f"{len(results['missing']['required_packages'])} 个必需包")
        if results["missing"]["data_files"]:
            missing_parts.append(f"{len(results['missing']['data_files'])} 个数据文件")
        if results["missing"]["outputs_dir"]:
            missing_parts.append(f"{len(results['missing']['outputs_dir'])} 个输出目录")
        if results["missing"]["custom_modules"]:
            missing_parts.append(f"{len(results['missing']['custom_modules'])} 个自定义模块")
        raise RuntimeError(
            f"Chapter {chapter} 环境检查失败。缺失: {', '.join(missing_parts)}。"
        )

    return results


def check_env(chapter: int, raise_on_error: bool = True) -> bool:
    """
    Notebook 环境检查的简化入口。

    自动完成所有检查：Python 版本、依赖包、数据文件、模型文件、输出目录、自定义模块。
    检查失败时默认抛出异常，阻止后续代码执行。

    参数:
        chapter: 章节号 (4-8)
        raise_on_error: 检查失败时是否抛出异常，默认 True

    返回:
        环境检查是否通过

    示例:
        在 Notebook 开头添加一行:
        ```python
        from setup_utils import check_env; check_env(4)
        ```
    """
    result = check_notebook_environment(
        chapter=chapter,
        raise_on_error=raise_on_error,
        verbose=True,
    )
    return result["success"]


if __name__ == "__main__":
    print_header("setup_utils - 环境设置工具")
    print_info(f"项目根目录: {PROJECT_ROOT}")
    print()

    for ch in range(3, 9):
        config = get_chapter_config(ch)
        if config:
            print_info(f"Chapter {config.chapter}: {config.name}")
            print(f"  Notebook: {config.notebook_file}")
            print(f"  必需包: {len(config.required_packages)} 个")
            print(f"  可选包: {len(config.optional_packages)} 个")
            print(f"  数据文件: {len(config.data_files)} 个")
            print(f"  模型文件: {len(config.model_files)} 个")
            print()
