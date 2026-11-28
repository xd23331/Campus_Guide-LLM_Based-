"""第十八天评测的纯函数，不直接执行，不联网、不读取配置或文件。

使用说明：
    由 scripts/evaluate_answers.py 调用，生成客观诊断、人工评分模板和汇总。
    单独测试：项目根目录运行
    .\\.venv\\Scripts\\python.exe -B -X utf8 -m unittest discover -s tests -p test_day18.py -v
    参考引文只用于生成结果后的对照，不能送入真实模型或参与检索排序。
    字面覆盖与来源匹配不是语义评分；四项语义评分必须由人填写。
"""

from __future__ import annotations

import hashlib
import json


DIMENSIONS = ("coverage", "citation_relevance", "historical_dates", "refusal")
RUBRIC = {
    "coverage": "要点覆盖：2=全部正确覆盖；1=部分覆盖；0=未覆盖/错误/有答案但拒答。仅有答案题适用。",
    "citation_relevance": "引用相关性：2=全部引文直接支持问题；1=部分相关或冗余；0=无关/误导。仅answered适用。",
    "historical_dates": "历史日期：2=正确理解通知年份/相对日期且不当作当前政策；1=含糊；0=错年/错日期/误作现行。无日期风险也可评2，但须人工核对。",
    "refusal": "无答案拒答：2=因材料不足而明确拒答且不编造；1=仅因格式/引用异常而安全拒答或范围含糊；0=仍回答缺失内容。仅无答案题适用。",
}
FLAGS = {
    "retrieval_evidence_missing": "Top3未包含全部参考依据，属于候选遗漏，不通过改答案掩盖。",
    "answerable_refused": "题库有答案但本次拒答；应结合候选覆盖区分检索遗漏与模型选择问题。",
    "answer_reference_evidence_missing": "核验后回答未逐字覆盖全部参考引文，仅是字面诊断，不替代语义评分。",
    "model_output_invalid": "模型输出协议不合规，后端安全拒答，不算正确理解无答案。",
    "citation_invalid": "模型所选引文未通过核验，后端安全拒答，不算正确理解无答案。",
    "unanswerable_answered": "无答案题仍提供摘录，需人工检查是否使用了真实但无关的通知。",
    "citation_snapshot_mismatch": "引文区间或来源与本次候选不一致，不能宣称定位核验通过。",
}


def digest(value: object) -> str:
    """以稳定JSON计算摘要，让人工评分绑定本次结果，不能套用另一轮评分。"""
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def diagnostics(question: dict, candidates: list[dict], response: dict | None) -> dict:
    """只计算可复核的字面事实；不把题库答案泄露给检索器/真实模型。

    同一个参考要点必须完整出现在正确来源的某一片段/引文里，不能跨片拼接，
    也不能用其他通知的同句冒充。未执行或失败的模型响应记None，不记“拒答成功”。
    """
    evidence = question["evidence"]
    retrieved = [
        any(c["document_id"] == question["document_id"] and quote in c["text"] for c in candidates)
        for quote in evidence
    ] if question["answerable"] else None
    citations = response["citations"] if response else []
    quoted = [
        any(c["document_id"] == question["document_id"] and quote in c["quote"] for c in citations)
        for quote in evidence
    ] if question["answerable"] and response else None
    by_id = {c["chunk_id"]: c for c in candidates}
    integrity = []
    for citation in citations:
        candidate = by_id.get(citation["chunk_id"])
        start = citation["quote_start"] - candidate["document_start"] if candidate else -1
        end = citation["quote_end"] - candidate["document_start"] if candidate else -1
        integrity.append(bool(
            candidate and 0 <= start < end <= len(candidate["text"])
            and candidate["text"][start:end] == citation["quote"]
            and all(citation[key] == candidate[key] for key in (
                "label", "document_id", "title", "source_url", "published_date", "page_number", "warnings",
            ))
        ))
    flags = []
    if retrieved is not None and not all(retrieved):
        flags.append("retrieval_evidence_missing")
    if response:
        if response["refusal_reason"] == "invalid_model_output":
            flags.append("model_output_invalid")
        elif response["refusal_reason"] == "invalid_citation":
            flags.append("citation_invalid")
        if question["answerable"] and response["status"] == "refused":
            flags.append("answerable_refused")
        if quoted is not None and not all(quoted):
            flags.append("answer_reference_evidence_missing")
        if not question["answerable"] and response["status"] == "answered":
            flags.append("unanswerable_answered")
        if integrity and not all(integrity):
            flags.append("citation_snapshot_mismatch")
    return {
        "retrieved_reference_coverage": retrieved,
        "quoted_reference_coverage": quoted,
        # 没有引文不是“全部引文通过”，避免空集合的all()产生误导。
        "citation_integrity": all(integrity) if integrity else None,
        "refusal_observed": response["status"] == "refused" if response else None,
        "flags": flags,
    }


def applicable(row: dict) -> set[str]:
    """调用错误不能人工评成正确拒答；只有得到业务响应后才允许语义评分。"""
    if row["state"] != "ok":
        return set()
    result = {"historical_dates"}
    if row["question"]["answerable"]:
        result.add("coverage")
    else:
        result.add("refusal")
    if row["response"]["status"] == "answered":
        result.add("citation_relevance")
    return result


def review_template(result: dict) -> dict:
    """null=待评分，na=不适用；不自动填入任何语义分数。"""
    return {
        "results_sha256": digest(result),
        "reviewer": "",
        "cases": [{
            "question_id": row["question"]["question_id"],
            "scores": {key: None if key in applicable(row) else "na" for key in DIMENSIONS},
            "notes": "",
        } for row in result["cases"]],
    }


def summarize(result: dict, review: dict) -> dict:
    """严格校验人工表：不允许多题/漏题、布尔冒充数字、过期表或无解释的低分。

    允许尚未完成的表，汇总时显示已评/适用分母，不能隐去未评题声称整体通过。
    任一实际评分要求署名；任何低于2的评分要求逐题解释失败原因。
    """
    if (
        not isinstance(review, dict) or set(review) != {"results_sha256", "reviewer", "cases"}
        or review["results_sha256"] != digest(result) or not isinstance(review["reviewer"], str)
        or not isinstance(review["cases"], list) or len(review["cases"]) != len(result["cases"])
    ):
        raise ValueError("评分表与本次结果不匹配。")
    by_id = {}
    for item in review["cases"]:
        if not isinstance(item, dict) or set(item) != {"question_id", "scores", "notes"}:
            raise ValueError("评分行结构错误。")
        key = item["question_id"]
        if not isinstance(key, str) or key in by_id:
            raise ValueError("评分题号重复或非法。")
        by_id[key] = item
    if set(by_id) != {r["question"]["question_id"] for r in result["cases"]}:
        raise ValueError("评分题号不一致。")
    dimensions = {key: {"eligible": 0, "scored": 0, "full_score": 0, "points": 0} for key in DIMENSIONS}
    complete = 0
    failures = []
    for row in result["cases"]:
        item = by_id[row["question"]["question_id"]]
        scores, active = item["scores"], applicable(row)
        if (
            not isinstance(scores, dict) or set(scores) != set(DIMENSIONS)
            or not isinstance(item["notes"], str) or len(item["notes"]) > 4000
        ):
            raise ValueError("评分字段错误。")
        filled, low = 0, False
        for key in DIMENSIONS:
            score = scores[key]
            if key not in active:
                if score != "na":
                    raise ValueError("不适用维度必须为na。")
                continue
            metric = dimensions[key]
            metric["eligible"] += 1
            if score is None:
                continue
            if type(score) is not int or score not in (0, 1, 2):
                raise ValueError("适用维度只能填写null或整数0/1/2。")
            if not review["reviewer"].strip():
                raise ValueError("填写分数时必须填写reviewer。")
            filled += 1
            low |= score < 2
            metric["scored"] += 1
            metric["points"] += score
            metric["full_score"] += score == 2
        if low and not item["notes"].strip():
            raise ValueError("低于2分必须填写失败原因notes。")
        if active and filled == len(active):
            complete += 1
        if low:
            failures.append(row["question"]["question_id"])
    return {
        "mode": result["mode"], "cases": len(result["cases"]),
        "responses": sum(row["state"] == "ok" for row in result["cases"]),
        "complete_reviews": complete, "dimensions": dimensions, "human_failure_cases": failures,
        "real_effect_evaluated": result["mode"] == "real"
        and complete == len(result["cases"]) and complete > 0,
    }
