"""文档元数据推断。

扫描知识库目录或后台上传文档时，从「目录结构 + 文件名」推断可检索元数据。

约定（与知识库目录组织方式一致）：
- 学院：文件所在目录路径中第一段带「学院」的目录名，如
  ``knowledge_base/水利学院/xxx.pdf``、``knowledge_base/graduate/计算机学院/培养方案/xxx.pdf``；
  目录缺失或只是存放位置（uploads/common/专升本 等）时，退回按常用学院名匹配。
- 专业：文件名中「…专业培养方案」的「…」部分，如
  ``人工智能专业培养方案.pdf`` → ``人工智能``。非培养方案类文档不猜专业，
  避免造出并不存在的专业节点。
- 文档类型 / 学生层次：按文件名与路径关键词匹配。

推断结果同时供知识库文档表（documents.college / documents.major）与
知识图谱建图使用，保证「图谱里有的，知识库里一定有」。
"""

from pathlib import Path
from typing import Any, Dict

# 这些目录只是存放位置或分班方式，不代表学科归属
NON_COLLEGE_DIRS = {
    "uploads",
    "common",
    "knowledge_base",
    "templates",
    "data",
    "graduate",
    "undergraduate",
    "专升本",
    "卓越班",
}

# 常用学院名：仅在目录信息缺失时作为兜底匹配
COLLEGE_KEYWORDS = (
    "计算机学院",
    "水利学院",
    "电气工程学院",
    "土木与交通学院",
    "机械学院",
    "环境与市政工程学院",
    "管理与经济学院",
    "数学与统计学院",
    "外国语学院",
    "法学院",
    "艺术学院",
)

DOC_TYPE_KEYWORDS = (
    ("training_plan", ("培养方案", "培养计划")),
    ("student_handbook", ("学生手册", "手册")),
    ("course_outline", ("课程大纲", "教学大纲")),
    ("notice", ("通知", "公告")),
    ("policy", ("政策", "规定")),
)

STUDENT_LEVEL_KEYWORDS = (
    ("undergraduate", ("本科", "本科生")),
    ("graduate", ("研究生", "硕士")),
    ("doctoral", ("博士",)),
)

# 培养方案类文件名的固定后缀，长的写在前面优先匹配
TRAINING_PLAN_MARKERS = ("专业培养方案", "专业培养计划", "培养方案", "培养计划")

# 专业名首尾需要去掉的分隔符（括号有语义，如「能源与动力工程（水动、热动）」，不在此列）
_MAJOR_STRIP_CHARS = " \t-_·"

# 学院名特征：出现即说明这段文本是学院而非专业
COLLEGE_SUFFIX = "学院"


def extract_major(filename: str) -> str | None:
    """从文件名推断专业名称，无法可靠判断时返回 None。

    规则：取「…专业培养方案」中「专业」之前的部分，从而把
    「人工智能专业（专升本)培养方案」「地质工程专业（卓越班）培养方案」
    这类修饰语一并去掉；像「计算机学院研究生培养方案」这样明显是学院
    层面的文档不猜专业。
    """
    stem = Path(filename).stem
    for marker in TRAINING_PLAN_MARKERS:
        index = stem.find(marker)
        if index <= 0:
            continue

        major = stem[:index].split("专业")[0].strip(_MAJOR_STRIP_CHARS)
        if len(major) < 2 or major.startswith(("（", "(")) or COLLEGE_SUFFIX in major:
            continue
        return major
    return None


def extract_college(filename: str = "", path_str: str = "", directory: str = "") -> str | None:
    """推断学院。

    优先级：目录路径中第一段带「学院」的目录（形如
    ``graduate/计算机学院/培养方案`` 也能取到真正的学院）→ 第一段有效目录
    （约定知识库按学院分目录）→ 路径/文件名中的学院关键词。
    """
    segments = [segment.strip() for segment in (directory or "").split("/") if segment.strip()]

    for segment in segments:
        if COLLEGE_SUFFIX in segment:
            return segment

    for segment in segments:
        if segment not in NON_COLLEGE_DIRS:
            return segment

    haystack = f"{path_str} {filename}"
    for college in COLLEGE_KEYWORDS:
        if college in haystack:
            return college
    return None


def extract_metadata(
    filename: str,
    path_str: str = "",
    directory: str = "",
    text: str = "",
) -> Dict[str, Any]:
    """推断文档元数据。

    Args:
        filename: 文件名（含扩展名）
        path_str: 完整路径或相对路径，用于关键词匹配
        directory: 文件所在目录（相对知识库根目录，可多段，用 ``/`` 分隔）
        text: 文档正文片段（上传时可用于补充判断）

    Returns:
        含 doc_type / student_level / college / major 的字典
    """
    haystack = f"{path_str} {filename} {text}"

    doc_type = "other"
    for candidate, keywords in DOC_TYPE_KEYWORDS:
        if any(keyword in haystack for keyword in keywords):
            doc_type = candidate
            break

    student_level = "all"
    for candidate, keywords in STUDENT_LEVEL_KEYWORDS:
        if any(keyword in haystack for keyword in keywords):
            student_level = candidate
            break

    return {
        "doc_type": doc_type,
        "student_level": student_level,
        "college": extract_college(filename, path_str, directory),
        "major": extract_major(filename),
    }
