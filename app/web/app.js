/* 使用说明：由首页defer加载，不单独运行，修改后刷新网页。
 * 第十六天：GET /health；POST /rag/preview只做本机检索；
 * 预览错误按固定代码分类，超限展示实际字符数；原始异常/服务端任意文本不直接显示。
 * POST /rag/ask必须带本次预览凭证、勾选确认并通过最终确认，可能产生费用。
 * 不自动重试，不写浏览器存储，不打印问题/材料/凭证，不读取或展示API Key。
 * 通知/问题/答案均以textContent展示，绝不作为HTML执行。
 * 第十七天增加实际引用、用量与拒答原因，使用现有GET /documents及详情接口浏览全文。
 * evidence.js必须先加载；全文高亮按Python码点校验，正文变化时不强行定位。
 * 第二十三天：预算内选片默认关闭；请求、检索、采用数量可见，修改选项使旧预览失效。
 */
"use strict";

(() => {
  const $ = (selector) => document.querySelector(selector);
  const evidence = window.CampusEvidence;
  const form = $("#question-form");
  const question = $("#question");
  const topK = $("#top-k");
  const fitBudget = $("#fit-context-budget");
  const count = $("#character-count");
  const error = $("#input-error");
  const status = $("#draft-status");
  const previewButton = $("#preview-button");
  const consent = $("#external-consent");
  const generate = $("#generate-answer");
  let revision = 0;
  let preview = null;
  let controller = null;
  let expiryTimer = null;
  let generating = false;

  // 与Python的len一致，单个emoji按Unicode码点而非UTF-16单元计数。
  const characterLength = (value) => Array.from(value).length;
  const addText = (parent, tag, text, className = "") => {
    const node = document.createElement(tag);
    node.textContent = text;
    node.className = className;
    parent.append(node);
    return node;
  };
  function clearAuthorization() {
    clearTimeout(expiryTimer);
    preview = null;
    consent.checked = false;
    consent.disabled = true;
    generate.disabled = true;
  }
  function clearAnswer() {
    $("#answer-empty").hidden = false;
    $("#answer-text").hidden = true;
    $("#answer-text").textContent = "";
    $("#answer-status").textContent = "未生成";
    $("#answer-details").hidden = true;
    $("#answer-metrics").replaceChildren();
    $("#citation-list").replaceChildren();
    $("#citation-count").textContent = "0";
    $("#refusal-reason").textContent = "";
    $("#refusal-reason").hidden = true;
    $("#answer-notice").textContent = "";
    $("#citation-empty").hidden = true;
    $(".answer-section").dataset.state = "empty";
  }
  function clearMaterials() {
    $("#candidate-list").replaceChildren();
    $("#candidate-count").textContent = "0";
    $("#material-empty").hidden = false;
    $("#preview-summary").textContent = "";
    $("#full-material").hidden = true;
    $("#full-material").open = false;
    $("#material-text").textContent = "";
  }
  function updateDraft() {
    // 取消客户端等待并用版本号丢弃迟到结果；取消等待不保证服务端停止检索。
    revision += 1;
    controller?.abort();
    controller = null;
    previewButton.disabled = false;
    previewButton.textContent = "预览材料";
    clearAuthorization();
    clearMaterials();
    clearAnswer();
    const length = characterLength(question.value);
    count.textContent = `${length} / 500`;
    count.classList.toggle("over-limit", length > 500);
    question.removeAttribute("aria-invalid");
    error.textContent = "";
    status.classList.remove("ready");
    status.textContent = length ? "问题已修改，请重新预览" : "尚未提交问题";
    $("#privacy-status").textContent = "尚未外发";
  }
  function validInput() {
    const length = characterLength(question.value);
    const k = Number(topK.value);
    const message = !question.value.trim() ? "请输入问题，不能只填写空格。"
      : length > 500 ? "问题不能超过500字符，请精简后再预览。"
      : !Number.isInteger(k) || k < 1 || k > 8 ? "候选片段数必须为1至8。" : "";
    if (message) {
      error.textContent = message;
      question.setAttribute("aria-invalid", "true");
      status.textContent = "问题未通过检查";
      question.focus();
      return false;
    }
    return true;
  }
  question.addEventListener("input", updateDraft);
  topK.addEventListener("change", updateDraft);
  fitBudget.addEventListener("change", updateDraft);
  document.querySelectorAll(".example").forEach((button) => {
    button.addEventListener("click", () => {
      question.value = button.dataset.question;
      updateDraft();
      question.focus();
    });
  });
  $("#reset-question").addEventListener("click", () => {
    form.reset();
    updateDraft();
    question.focus();
  });

  function appendSource(parent, value) {
    const source = evidence.sourceUrl(value);
    if (!source) {
      addText(parent, "span", "来源链接不可用", "candidate-meta");
      return;
    }
    const link = addText(parent, "a", "查看原始通知");
    link.href = source;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  }

  function documentButton(parent, text, documentId, excerpt = null) {
    const button = addText(parent, "button", text, "document-open-button");
    button.type = "button";
    button.addEventListener("click", () => openDocument(documentId, excerpt));
  }

  function showAnswer(data) {
    if (!evidence.validAnswer(data)) throw new Error("response");
    $("#answer-empty").hidden = true;
    $("#answer-text").hidden = false;
    $("#answer-text").textContent = data.answer;
    $("#answer-details").hidden = false;
    $("#answer-status").textContent = data.status === "answered" ? "引文匹配通过" : "本次拒答";
    $(".answer-section").dataset.state = data.status;
    const reasonText = {
      insufficient_evidence: "本次候选材料不足，无法提供经校验的摘录；不表示已证明整个知识库没有答案。",
      invalid_model_output: "模型返回格式不合规，本次不展示未验证的模型内容。",
      invalid_citation: "模型所选引用无法通过校验，本次不展示未验证引文。",
    };
    $("#refusal-reason").hidden = data.status !== "refused";
    $("#refusal-reason").textContent = reasonText[data.refusal_reason] ?? "";
    const metrics = $("#answer-metrics");
    metrics.replaceChildren();
    for (const [name, value] of [
      ["本地检索", `${data.retrieval_seconds.toFixed(2)}秒`],
      ["模型调用", `${data.elapsed_seconds.toFixed(2)}秒`],
      ["完整材料", `${data.context_characters}字符`],
      ["输入 tokens", data.usage.prompt_tokens ?? "未提供"],
      ["输出 tokens", data.usage.completion_tokens ?? "未提供"],
      ["合计 tokens", data.usage.total_tokens ?? "未提供"],
    ]) {
      const pair = document.createElement("div");
      addText(pair, "dt", name);
      addText(pair, "dd", String(value));
      metrics.append(pair);
    }
    $("#answer-notice").textContent = data.notice;
    const list = $("#citation-list");
    list.replaceChildren();
    $("#citation-count").textContent = String(data.citations.length);
    $("#citation-empty").hidden = data.citations.length !== 0;
    data.citations.forEach((citation, index) => {
      const item = document.createElement("article");
      item.className = "citation";
      addText(item, "h3", `${index + 1}. [${citation.label}] ${citation.title}`);
      addText(item, "blockquote", citation.quote, "citation-quote");
      addText(item, "p", `发布日期：${citation.published_date ?? "未提供"} · 页码：${citation.page_number ?? "无页码"} · 原文区间：[${citation.quote_start}, ${citation.quote_end})`, "candidate-meta");
      for (const warning of citation.warnings) addText(item, "p", `注意：${warning}`, "candidate-warning");
      const actions = document.createElement("div");
      actions.className = "citation-actions";
      documentButton(actions, "定位全文", citation.document_id, {
        start: citation.quote_start, end: citation.quote_end, quote: citation.quote,
      });
      appendSource(actions, citation.source_url);
      item.append(actions);
      list.append(item);
    });
  }

  // 通知浏览与问答草稿互相独立：仅用现有只读接口，不触发检索/授权/模型调用。
  const documentDialog = $("#document-dialog");
  const documentSearch = $("#document-search");
  let documentRevision = 0;
  let documentController = null;
  let documents = [];
  let currentDocumentId = null;
  let currentExcerpt = null;

  function ensureDocumentDialog() {
    if (!documentDialog.open) documentDialog.showModal();
  }
  function resetDocumentView(detail) {
    $("#document-list").replaceChildren();
    $("#document-reader").hidden = true;
    $("#document-content").replaceChildren();
    $("#document-location").textContent = "";
    $("#document-count").hidden = true;
    $("#document-filter").hidden = detail;
    $("#back-to-documents").hidden = !detail;
    $("#document-message").textContent = "正在读取本机通知…";
    $("#document-dialog-body").scrollTop = 0;
  }
  async function loadDocumentData(url, detail, render) {
    documentRevision += 1;
    const current = documentRevision;
    documentController?.abort();
    const activeController = new AbortController();
    documentController = activeController;
    resetDocumentView(detail);
    documentSearch.disabled = true;
    const timer = setTimeout(() => activeController.abort(), 15000);
    try {
      const response = await fetch(url, { method: "GET", cache: "no-store", signal: activeController.signal });
      if (current !== documentRevision) return;
      if (!response.ok) throw new Error(response.status === 404 ? "missing" : "unavailable");
      const data = await response.json();
      if (current !== documentRevision || !documentDialog.open) return;
      $("#document-message").textContent = "";
      render(data);
    } catch (failure) {
      if (current !== documentRevision) return;
      resetDocumentView(detail);
      $("#document-message").textContent = failure.message === "missing"
        ? "该通知不存在或已移除，请返回目录核对。"
        : "通知读取失败，请检查本机服务后点击重新加载；未调用模型。";
    } finally {
      clearTimeout(timer);
      if (current === documentRevision) {
        documentController = null;
        documentSearch.disabled = false;
      }
    }
  }
  function filterDocuments() {
    const term = documentSearch.value.trim().toLocaleLowerCase();
    const filtered = documents.filter((item) => `${item.title}\n${item.publisher}`.toLocaleLowerCase().includes(term));
    const list = $("#document-list");
    list.replaceChildren();
    $("#document-count").hidden = false;
    $("#document-count").textContent = `显示${filtered.length} / 共${documents.length}篇`;
    for (const item of filtered) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "document-row";
      addText(button, "strong", item.title);
      addText(button, "span", `${item.published_date ?? "日期未提供"} · ${item.publisher || "部门未提供"} · ${item.format.toUpperCase()}${item.status === "needs_review" ? " · 待人工检查" : ""}`);
      button.addEventListener("click", () => openDocument(item.document_id));
      list.append(button);
    }
    $("#document-message").textContent = filtered.length ? "" : "没有匹配的通知。";
  }
  function openDirectory() {
    ensureDocumentDialog();
    currentDocumentId = null;
    currentExcerpt = null;
    documents = [];
    documentSearch.value = "";
    loadDocumentData("/documents", false, (data) => {
      if (!Array.isArray(data) || !data.every(evidence.validSummary)) throw new Error("response");
      documents = data;
      filterDocuments();
    });
  }
  function openDocument(documentId, excerpt = null) {
    if (!evidence.validDocumentId(documentId)) return;
    ensureDocumentDialog();
    currentDocumentId = documentId;
    currentExcerpt = excerpt;
    loadDocumentData(`/documents/${encodeURIComponent(documentId)}`, true, (data) => {
      if (!evidence.validDocument(data, documentId)) throw new Error("response");
      $("#document-reader").hidden = false;
      $("#document-title").textContent = data.title;
      $("#document-meta").textContent = `发布日期：${data.published_date ?? "未提供"} · 发布部门：${data.publisher || "未提供"} · ${data.format.toUpperCase()} · ${data.status === "needs_review" ? "待人工检查" : "已有可读正文"}`;
      $("#document-source").replaceChildren();
      appendSource($("#document-source"), data.source_url);
      $("#document-warnings").replaceChildren();
      for (const warning of data.warnings) addText($("#document-warnings"), "p", `注意：${warning}`);
      const content = $("#document-content");
      const parts = excerpt ? evidence.excerptParts(data.text, excerpt.start, excerpt.end, excerpt.quote) : null;
      if (parts) {
        content.append(document.createTextNode(parts.before));
        const mark = addText(content, "mark", parts.match);
        content.append(document.createTextNode(parts.after));
        $("#document-location").textContent = `原文区间[${excerpt.start}, ${excerpt.end})逐字匹配；历史通知请核对日期。`;
        mark.scrollIntoView({ block: "center" });
      } else {
        content.textContent = data.text;
        $("#document-location").textContent = excerpt
          ? "当前正文与引用快照不一致，未高亮；请核对材料并重新预览。"
          : "以下为处理后的完整正文；图片和附件内容可能缺失。";
      }
      content.focus({ preventScroll: true });
    });
  }
  $("#open-documents").addEventListener("click", openDirectory);
  $("#close-documents").addEventListener("click", () => documentDialog.close());
  $("#back-to-documents").addEventListener("click", openDirectory);
  $("#reload-documents").addEventListener("click", () => {
    if (currentDocumentId) openDocument(currentDocumentId, currentExcerpt);
    else openDirectory();
  });
  documentSearch.addEventListener("input", filterDocuments);
  documentDialog.addEventListener("close", () => {
    // 关闭/按Esc时失效旧请求，晚返回的数据不能重新打开阅读器或覆盖下一篇通知。
    documentRevision += 1;
    documentController?.abort();
    documentController = null;
    documents = [];
    resetDocumentView(false);
  });

  function showMaterials(data) {
    $("#material-empty").hidden = true;
    $("#candidate-count").textContent = String(data.retrieved_chunks.length);
    const list = $("#candidate-list");
    for (const chunk of data.retrieved_chunks) {
      const item = document.createElement("article");
      item.className = "candidate";
      addText(item, "h3", `${chunk.label} · ${chunk.title}`);
      addText(item, "p", `日期：${chunk.published_date ?? "未提供"} · 页码：${chunk.page_number ?? "不适用"} · 相似度：${chunk.score.toFixed(3)}（非正确率）`, "candidate-meta");
      addText(item, "p", `片段：${chunk.chunk_id} · 原文区间：[${chunk.document_start}, ${chunk.document_end})`, "candidate-meta");
      appendSource(item, chunk.source_url);
      documentButton(item, "查看本机全文", chunk.document_id, {
        start: chunk.document_start, end: chunk.document_end, quote: chunk.text,
      });
      addText(item, "p", chunk.text, "candidate-text");
      for (const warning of chunk.warnings) addText(item, "p", `注意：${warning}`, "candidate-warning");
      list.append(item);
    }
    $("#preview-summary").textContent = `本机预览完成 · ${evidence.selectionSummary(data)} · 完整材料${data.context_characters}/6000字符 · 检索${data.retrieval_seconds.toFixed(2)}秒 · 10分钟内有效`;
    $("#material-text").textContent = data.material;
    $("#full-material").hidden = false;
  }
  form.addEventListener("submit", async (event) => {
    event.preventDefault(); // 不进行原生表单导航，问题不进入URL。
    if (generating) return;
    updateDraft();
    if (!validInput()) return;
    const current = revision;
    const input = { question: question.value, top_k: Number(topK.value), fit_context_budget: fitBudget.checked };
    const activeController = new AbortController();
    controller = activeController;
    previewButton.disabled = true;
    previewButton.textContent = "本机检索中…";
    status.textContent = "正在加载本地模型和检索材料，首次可能较慢；未外发";
    // 首次CPU模型加载可能较慢，超时只停止等待，不重试或外发。
    const timer = setTimeout(() => activeController.abort(), 120000);
    try {
      const response = await fetch("/rag/preview", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(input), signal: activeController.signal, cache: "no-store",
      });
      if (current !== revision) return;
      if (!response.ok) {
        const payload = await response.json().catch(() => null);
        const failure = new Error("preview-http");
        failure.previewMessage = window.CampusEvidence.previewErrorMessage(response.status, payload);
        throw failure;
      }
      // 成功状态却没有合法JSON属于响应协议错误，不误报为网络连接中断。
      const data = await response.json().catch(() => { throw new Error("preview-response"); });
      if (current !== revision) return;
      if (data.question !== input.question || data.top_k !== input.top_k || !data.preview_token ||
          !evidence.validSelection(data, input)) throw new Error("local");
      showMaterials(data);
      preview = { token: data.preview_token, ...input, selection: data.selection,
        deadline: Date.now() + data.expires_in_seconds * 1000 };
      consent.disabled = false;
      status.classList.add("ready");
      status.textContent = "预览完成，请核对完整材料及服务商后再决定是否外发";
      expiryTimer = setTimeout(() => {
        clearAuthorization();
        status.classList.remove("ready");
        status.textContent = "预览已过期，请重新预览；未外发";
        $("#preview-summary").textContent = "此预览已过期，下方材料仅供查看，不能用于生成";
      }, data.expires_in_seconds * 1000);
    } catch (failure) {
      if (current !== revision) return;
      clearAuthorization();
      clearMaterials();
      status.textContent = failure.name === "AbortError"
        ? "预览等待超时：请检查本地模型后手动重新预览；未外发"
        : failure.previewMessage || (failure instanceof TypeError
          ? "连接失败：无法连接本机服务，请确认启动窗口仍在运行；未外发"
          : "预览响应异常：请检查本机服务后重试；未外发");
    } finally {
      clearTimeout(timer);
      if (current === revision) {
        controller = null;
        previewButton.disabled = false;
        previewButton.textContent = "预览材料";
      }
    }
  });
  consent.addEventListener("change", () => {
    generate.disabled = generating || !preview || !consent.checked || Date.now() >= preview.deadline;
  });
  function lockInputs(locked) {
    // 生成期间不允许修改已确认问题；禁用按钮也阻止快速重复点击。
    for (const element of form.querySelectorAll("button, textarea, select, input")) element.disabled = locked;
  }
  generate.addEventListener("click", async () => {
    if (generating || !preview || !consent.checked || Date.now() >= preview.deadline) return;
    if (question.value !== preview.question || Number(topK.value) !== preview.top_k ||
        fitBudget.checked !== preview.fit_context_budget) {
      updateDraft();
      return;
    }
    const accepted = window.confirm(
      `即将把以下问题和预览中的完整候选材料发送给本机“模型配置.py”所指定的外部服务。\n\n问题：${preview.question}\n${evidence.selectionSummary(preview)}\n\n请确认已核对服务商与材料隐私，接受可能费用。失败或超时也可能计费，不会自动重试。\n\n确认外发并生成？`,
    );
    if (!accepted) return;
    const snapshot = preview;
    clearAuthorization(); // 凭证在发起前从页面状态移除，失败也必须重新预览。
    generating = true;
    lockInputs(true);
    $("#privacy-status").textContent = "已确认外发";
    $("#answer-status").textContent = "正在请求";
    $(".answer-section").dataset.state = "loading";
    status.textContent = "已提交确认请求，正在处理；请勿重复操作，关闭页面不保证取消计费";
    let failureMessage = "连接中断，外发和计费状态未知；未重试，请核对服务商记录。";
    try {
      const response = await fetch("/rag/ask", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: snapshot.question, top_k: snapshot.top_k,
          fit_context_budget: snapshot.fit_context_budget,
          preview_token: snapshot.token, confirm_external_call: true,
        }), cache: "no-store",
      });
      if (!response.ok) {
        const messages = {
          400: "未确认外发，请重新预览。",
          409: "预览已失效或已使用，未外发，请重新预览。",
          422: "请求参数错误，未外发，请重新预览。",
          503: "配置或本地服务不可用，未外发，请检查后重新预览。",
          502: "模型调用失败，可能已计费；未重试。",
          504: "模型请求超时，可能已计费；未重试。",
        };
        failureMessage = messages[response.status] ?? "请求失败，外发及计费状态未知；未重试，请核对服务商记录。";
        throw new Error("request");
      }
      failureMessage = "返回格式异常，可能已计费；未重试。";
      const data = await response.json();
      showAnswer(data);
      status.textContent = "本次请求已完成；引文存在不保证相关性或完整性，再次生成需重新预览";
    } catch {
      $("#answer-status").textContent = "请求未完成";
      $(".answer-section").dataset.state = "error";
      // 不显示网络异常原文或响应正文，避免夹带服务地址、用户输入或内部信息。
      status.textContent = failureMessage;
    } finally {
      generating = false;
      lockInputs(false);
      $("#preview-summary").textContent = "本次预览凭证已使用；再次生成需重新预览和确认";
    }
  });
  updateDraft();

  async function checkHealth() {
    const connection = $("#connection");
    try {
      const response = await fetch("/health", { method: "GET", cache: "no-store", signal: AbortSignal.timeout(5000) });
      const data = await response.json();
      if (!response.ok || data.status !== "ok") throw new Error("unavailable");
      connection.classList.add("online");
      $("#connection-text").textContent = "本机服务在线";
    } catch {
      connection.classList.add("offline");
      $("#connection-text").textContent = "服务不可用";
    }
  }
  checkHealth();
})();
