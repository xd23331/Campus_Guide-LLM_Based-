"""第十九天相邻片段实验算法，不直接执行、不加载模型或读取文件。

使用说明：
    由scripts/compare_retrieval.py传入同一次真实Top20检索结果。
    仅比较Top3与其同文档、同页的直接相邻片；不递归扩张、不跨页拼接，
    不使用题号、参考答案或期望文档选片。现有在线LocalRetriever.search不改变。
    测试：项目根目录运行Python -m unittest discover -s tests -p test_day19.py -v。
    输出仍按原余弦分数排序，重新编号rank以满足已有build_context契约，不伪造分数。
"""

from __future__ import annotations

import math
from dataclasses import replace

from app.retrieval import SearchHit


STRATEGIES = ("top3", "top5", "top8", "top3_neighbors")


def validate_pool(pool: list[SearchHit]) -> None:
    """实验必须用合法的统一候选池；拒绝重复、乱序和异常分数，不修正错误输入。"""
    if not pool or len(pool) > 20:
        raise ValueError("候选池数量错误。")
    seen = set()
    for index, hit in enumerate(pool, 1):
        if (
            type(hit.rank) is not int or hit.rank != index or hit.chunk.chunk_id in seen
            or type(hit.score) not in {int, float}
            or not math.isfinite(hit.score) or not -1 <= hit.score <= 1
            or index > 1 and pool[index - 2].score < hit.score
        ):
            raise ValueError("候选池排名、分数或唯一性错误。")
        seen.add(hit.chunk.chunk_id)


def choose(pool: list[SearchHit], strategy: str) -> list[SearchHit]:
    """不看问题语义/答案的确定性选片，最多8片、始终保留原Top3。

    邻片只从原Top20里选择：如果同页相邻片不在Top20，本算法不会从全库补入，
    也不把缺失邻片赋予种子分数。三个种子一次性固定，新增片不再产生新邻片。
    超过8片时按原余弦排名保留前8；Top3不会被丢弃，材料预算另由build_context检查。
    """
    validate_pool(pool)
    if strategy not in STRATEGIES:
        raise ValueError("实验策略不存在。")
    if strategy != "top3_neighbors":
        selected = pool[:int(strategy.removeprefix("top"))]
    else:
        seeds = pool[:3]
        selected = [
            hit for hit in pool if any(
                hit.chunk.document_id == seed.chunk.document_id
                and hit.chunk.document_sha256 == seed.chunk.document_sha256
                and hit.chunk.page_number == seed.chunk.page_number
                and abs(hit.chunk.chunk_index - seed.chunk.chunk_index) <= 1
                for seed in seeds
            )
        ][:8]
    # SearchHit不可变；replace创建新记录，不修改统一候选池和原chunk。
    return [replace(hit, rank=rank) for rank, hit in enumerate(selected, 1)]
