/* 使用说明：由首页在app.js之前以defer加载，不直接打开；无需额外依赖。
 * 第十七天共用的纯函数：安全来源链接、返回结构检查、Python码点区间定位、预览错误提示。
 * 不请求网络、不访问DOM、不读取配置或保存数据。Node测试见tests/test_day17_web.cjs。
 * 这些检查只保护网页展示，不替代服务端引用核验，也不证明答案语义正确。
 */
"use strict";

(() => {
  const isText = (value) => typeof value === "string";
  const nonempty = (value) => isText(value) && value.trim().length > 0;
  const optionalText = (value) => value === null || isText(value);
  const warnings = (value) => Array.isArray(value) && value.every(isText);
  const validDocumentId = (value) => isText(value) && /^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/.test(value);
  const finiteNumber = (value) => typeof value === "number" && Number.isFinite(value) && value >= 0;
  const optionalCount = (value) => value === null || (Number.isSafeInteger(value) && value >= 0);
  const refusalReasons = ["insufficient_evidence", "invalid_model_output", "invalid_citation"];

  function sourceUrl(value) {
    // 只为绝对HTTP(S)来源生成链接，不能执行资料中的javascript:或带账号的URL。
    if (!isText(value)) return null;
    try {
      const url = new URL(value);
      return ["https:", "http:"].includes(url.protocol) && !url.username && !url.password ? url.href : null;
    } catch {
      return null;
    }
  }

  function excerptParts(text, start, end, quote) {
    // 后端偏移是Python码点，不是JavaScript UTF-16单元；emoji之前/之内也须精确定位。
    if (!isText(text) || !nonempty(quote) || !Number.isSafeInteger(start) ||
        !Number.isSafeInteger(end) || start < 0 || end <= start) return null;
    const chars = Array.from(text);
    if (end > chars.length || chars.slice(start, end).join("") !== quote) return null;
    // 不模糊搜索或回退到另一处同句，防止资料变化后高亮错误位置。
    return { before: chars.slice(0, start).join(""), match: quote, after: chars.slice(end).join("") };
  }

  function validCitation(item) {
    return item !== null && typeof item === "object" &&
      /^C[1-8]$/.test(item.label) && validDocumentId(item.document_id) &&
      nonempty(item.chunk_id) && nonempty(item.title) && nonempty(item.quote) &&
      optionalText(item.source_url) && optionalText(item.published_date) &&
      (item.page_number === null || (Number.isSafeInteger(item.page_number) && item.page_number >= 1)) &&
      Number.isSafeInteger(item.quote_start) && item.quote_start >= 0 &&
      Number.isSafeInteger(item.quote_end) && item.quote_end > item.quote_start &&
      item.quote_end - item.quote_start === Array.from(item.quote).length && warnings(item.warnings);
  }

  function validAnswer(data) {
    // 先整体检查再修改DOM，避免半个回答已经显示、后续字段报错时留下误导性结果。
    if (!data || !nonempty(data.answer) || !nonempty(data.notice) ||
        !Array.isArray(data.citations) || data.citations.length > 8 ||
        !data.citations.every(validCitation) || !finiteNumber(data.retrieval_seconds) ||
        !finiteNumber(data.elapsed_seconds) || !Number.isSafeInteger(data.context_characters) ||
        data.context_characters < 1 || data.context_characters > 6000 ||
        !data.usage || !["prompt_tokens", "completion_tokens", "total_tokens"].every((name) => optionalCount(data.usage[name]))) return false;
    if (data.status === "answered") return data.citations.length > 0 && data.refusal_reason === null;
    return data.status === "refused" && data.citations.length === 0 && refusalReasons.includes(data.refusal_reason);
  }

  function validSummary(item) {
    return item && validDocumentId(item.document_id) && nonempty(item.title) &&
      isText(item.publisher) && optionalText(item.source_url) && optionalText(item.published_date) &&
      ["txt", "pdf"].includes(item.format) && ["ok", "needs_review"].includes(item.status);
  }

  function validDocument(item, expectedId) {
    return validSummary(item) && item.document_id === expectedId && nonempty(item.text) && warnings(item.warnings);
  }

  function previewErrorMessage(status, payload) {
    // 只认固定错误代码和合法计数，不显示服务器原始message、路径、HTML或未知异常。
    const detail = payload && payload.detail;
    if (status === 503 && detail && typeof detail === "object") {
      if (detail.code === "context_budget_exceeded" &&
          Number.isSafeInteger(detail.context_characters) &&
          Number.isSafeInteger(detail.max_context_characters) && detail.max_context_characters > 0 &&
          detail.context_characters > detail.max_context_characters) {
        return `材料超限：材料共${detail.context_characters}字符，超过${detail.max_context_characters}字符上限，请减少候选片段数；未外发`;
      }
      const messages = {
        context_invalid: "候选材料异常：请检查片段数量、排序及内容；未外发",
        data_index_error: "资料或索引异常：请运行本地深度检查，核对原文、片段与向量是否一致；未外发",
        local_model_error: "本地检索模型异常：请检查模型文件、文本token长度及可用内存；未外发",
        dependency_error: "向量依赖异常：请检查项目Python环境及向量依赖；未外发",
        local_retrieval_error: "本地检索异常：请运行环境深度检查后重试；未外发",
      };
      if (Object.hasOwn(messages, detail.code)) return messages[detail.code];
    }
    const httpMessages = {
      400: "请求被拒绝：请使用启动窗口显示的本机地址，检查请求长度格式；未外发",
      403: "来源被拒绝：请直接打开本机首页，不从其他网站调用；未外发",
      413: "请求体超限：完整请求超过128KiB，请精简请求；未外发",
      422: "请求参数错误：问题须为1至500字符，候选片段数须为1至8；未外发",
      503: "本地预览不可用：服务未提供可识别的错误类型，请检查是否已重启到最新代码；未外发",
    };
    return Object.hasOwn(httpMessages, status) ? httpMessages[status]
      : "预览响应异常：请检查本机服务后重试；未外发";
  }

  function validSelection(data, input) {
    // 所有计数及原因必须自洽；不能因为HTTP 200就授权一份不明确的选片响应。
    const s = data?.selection;
    if (!s || !nonempty(data.material) || Array.from(data.material).length !== data.context_characters ||
        typeof s.fit_context_budget !== "boolean" ||
        ![s.requested_count, s.retrieved_count, s.selected_count].every((n) => Number.isInteger(n) && n >= 1 && n <= 8) ||
        s.requested_count !== input.top_k || s.fit_context_budget !== input.fit_context_budget ||
        s.retrieved_count > s.requested_count || s.selected_count > s.retrieved_count ||
        !Array.isArray(data.retrieved_chunks) || s.selected_count !== data.retrieved_chunks.length ||
        !Number.isSafeInteger(data.context_characters) || data.context_characters < 1 || data.context_characters > 6000 ||
        !Number.isSafeInteger(s.original_context_characters) || s.original_context_characters < data.context_characters ||
        !Array.isArray(s.reasons)) return false;
    const expected = [];
    if (s.retrieved_count < s.requested_count) expected.push("retrieval_shortfall");
    if (s.selected_count < s.retrieved_count) {
      if (!s.fit_context_budget || s.original_context_characters <= 6000) return false;
      expected.push("context_budget");
    } else if (s.original_context_characters !== data.context_characters) return false;
    return JSON.stringify(expected) === JSON.stringify(s.reasons);
  }

  function selectionSummary(data) {
    // 固定文案，不展示服务端任意原因文本；实际候选列表只含最终采用的完整片段。
    const s = data.selection;
    const reasons = [];
    if (s.reasons.includes("retrieval_shortfall")) reasons.push(`仅检索到${s.retrieved_count}片`);
    if (s.reasons.includes("context_budget")) reasons.push(`原材料${s.original_context_characters}字符超过6000，按排名减少尾部完整片段`);
    return `请求${s.requested_count}片 · 检索到${s.retrieved_count}片 · 实际采用${s.selected_count}片` +
      (reasons.length ? ` · 减少原因：${reasons.join("；")}` : " · 未减少片段");
  }

  window.CampusEvidence = Object.freeze({
    sourceUrl, excerptParts, validAnswer, validSummary, validDocument, validDocumentId, previewErrorMessage,
    validSelection, selectionSummary,
  });
})();
