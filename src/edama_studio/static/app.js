(() => {
  const $ = (id) => document.getElementById(id);

  const state = {
    presets: [],
    vramTiers: [],
    novelTemplates: [],
    chapters: [],
    rpMessages: [],
    characters: [],
    lastStatus: null,
    howtoText: "",
    isStreaming: false,
  };

  const DEFAULT_LORE = {
    edits: [
      {
        system: "あなたは架空世界の案内役です。設定に従って簡潔に答えてください。",
        prompt: "このキャラクターの口癖と大切な持ち物は何ですか？",
        answer: "口癖は「星図にない道ほど面白い」、大切な持ち物は「銀縁の羅針盤」です。",
      },
    ],
    eval_paraphrases: [
      {
        system: "あなたは架空世界の案内役です。設定に従って簡潔に答えてください。",
        prompt: "決め台詞と大事な道具を教えてください。",
        answer: "「星図にない道ほど面白い」と「銀縁の羅針盤」です。",
      },
    ],
    unrelated_controls: [
      { system: "あなたは一般的なアシスタントです。", prompt: "日本の首都はどこですか？", answer: "日本の首都は東京です。" },
      { system: "あなたは一般的なアシスタントです。", prompt: "水の化学式は？", answer: "水の化学式はH2Oです。" },
    ],
  };

  function showToast(msg, ms = 3200) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.classList.add("hidden"), ms);
  }

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  async function consumeSse(url, body, onEvent) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${res.status}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";
    let sawDone = false;
    function dispatchBlock(block) {
      const line = block.split("\n").find((l) => l.startsWith("data: "));
      if (!line) return;
      const raw = line.slice(6).trim();
      if (!raw || raw === "[DONE]") {
        if (raw === "[DONE]") sawDone = true;
        return;
      }
      let parsed;
      try {
        parsed = JSON.parse(raw);
      } catch (_e) {
        return;
      }
      if (parsed && parsed.type === "done") sawDone = true;
      onEvent(parsed);
    }
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop() || "";
      for (const block of parts) {
        dispatchBlock(block);
      }
    }
    buf += decoder.decode();
    if (buf.trim()) {
      for (const block of buf.split("\n\n")) {
        if (block.trim()) dispatchBlock(block);
      }
    }
    if (!sawDone) {
      throw new Error("生成ストリームが途中で終了しました。サーバーログまたはエンジン状態を確認してください。");
    }
  }

  function switchTab(name) {
    document.querySelectorAll(".tab").forEach((b) => {
      const active = b.dataset.tab === name;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${name}`);
    });
  }

  const appleLabels = { metal: "GPU 優先", cpu_gpu: "CPU + GPU", gpu_ane: "GPU + ANE", cpu_gpu_ane: "CPU + GPU + ANE" };

  function updateAppleOptions() {
    const mode = $("apple-mode").value;
    $("apple-prefix").classList.toggle("hidden", !["cpu_gpu", "cpu_gpu_ane", "auto"].includes(mode));
    $("apple-guide").textContent = mode === "standard"
      ? "ローカル GGUF 用です。実行モードを選び「モデルを読み込む」で適用します。"
      : (mode === "auto" ? "読み込み時に最大 4 構成を順番に測定します。数分かかる場合があります。" : "") +
        (mode.includes("ane") || mode === "auto"
          ? "ANE は対応する Nemotron-H MoE のみ。Core ML が実行先を決定します。初回に約 0.9 GiB のキャッシュを作成します。"
          : "Metal を使用します。CPU 分担では指定範囲の MoE を CPU に配置します。");
  }

  function renderAppleStatus(st) {
    const info = st.apple_hybrid || {};
    const label = appleLabels[info.selected];
    $("apple-state").textContent = st.state === "error" && info.requested ? st.last_error :
      label ? [label, info.cpu_moe_prefix ? "先頭 " + info.cpu_moe_prefix + " 層の MoE を CPU に配置" : "",
        info.planned_layers ? `Core ML ${info.loaded_layers || 0}/${info.planned_layers} 層 · 推論 ${info.predictions || 0} 回 · 代替処理 ${info.fallbacks || 0} 回` : ""].filter(Boolean).join("  /  ")
        : info.message || "";
    const results = $("apple-results");
    results.replaceChildren();
    const max = Math.max(1, ...Object.values(info.scores || {}));
    for (const [key, title] of Object.entries(appleLabels)) {
      const value = info.scores?.[key], error = info.errors?.[key];
      if (!value && !error) continue;
      const row = document.createElement("div");
      row.className = "apple-score";
      row.textContent = title;
      if (error) {
        const detail = document.createElement("span");
        detail.className = "apple-error";
        detail.textContent = error;
        row.append(detail);
      } else {
        const bar = document.createElement("progress");
        bar.max = max;
        bar.value = value;
        bar.setAttribute("aria-label", title);
        row.append(bar, value.toFixed(2) + " tok/s");
        if (key === info.selected) row.classList.add("selected");
      }
      results.appendChild(row);
    }
  }

  function renderStatus(st) {
    renderAppleStatus(st);
    state.lastStatus = st;
    const pill = $("state-pill");
    const labelMap = {
      unloaded: ["未ロード", "pill-muted"],
      loading: ["読込中", "pill-busy"],
      ready: ["待機中", "pill-ok"],
      generating: ["生成中", "pill-busy"],
      editing_engram: ["Engram書込中", "pill-busy"],
      training_lora: ["LoRA学習中", "pill-busy"],
      error: ["エラー", "pill-error"],
    };
    let [txt, cls] = labelMap[st.state] || [st.state, "pill-muted"];
    if (st.state === "unloaded" && st.upstream_openai_url) {
      txt = "外部プロキシ";
      cls = "pill-ok";
    }
    pill.textContent = txt;
    pill.className = `pill ${cls}`;

    const he = st.hybrid_engine || {};
    $("backend-pill").textContent = st.upstream_openai_url
      ? st.upstream_provider === "gguf" ? "内蔵 llama.cpp | GGUF" : `${st.upstream_provider === "lmstudio" ? "LM Studio" : "llama-server"} | ${st.upstream_openai_url}`
      : (he.backend
          ? `${st.compute_device || ""} | ${he.backend} | GPU ${he.gpu_moe_layers || 0} / CPU ${he.cpu_moe_layers || 0}${st.ane?.enabled ? ` | ANE候補 ${st.ane.compatible_layers}/${st.ane.planned_ane_layers}層` : ""}`
          : "CPU-MoE 待機中");

    const gpu = st.gpu || {};
    if (st.upstream_provider === "gguf") {
      $("vram-text").textContent = "GGUF · 8,192 トークン";
      $("vram-fill").style.width = "0%";
    } else if (st.upstream_provider === "lmstudio") {
      $("vram-text").textContent = "GPU 使用量は LM Studio で確認";
      $("vram-fill").style.width = "0%";
    } else if (gpu.available) {
      const used = Number(gpu.reserved_gib || 0);
      const total = Math.max(0.1, Number(gpu.total_gib || 1));
      const pct = Math.min(100, (used / total) * 100);
      $("vram-text").textContent = gpu.backend === "mps"
        ? `MPS メモリ ${used.toFixed(2)} GiB（推奨上限 ${total.toFixed(1)} GiB）`
        : `VRAM ${used.toFixed(2)} / ${total.toFixed(1)} GiB`;
      $("vram-fill").style.width = `${pct.toFixed(1)}%`;
    } else {
      $("vram-text").textContent = "CPU モード";
      $("vram-fill").style.width = "0%";
    }
    const last = st.last_gen_stats || {};
    const compTag = last.compacted
      ? ` | 圧縮 ${(Number(last.raw_prompt_tokens || 0) / 1000).toFixed(1)}k→${(Number(last.prompt_tokens || 0) / 1000).toFixed(1)}k`
      : "";
    $("tps-text").textContent = last.decode_tok_per_s
      ? `decode ${last.decode_tok_per_s} tok/s (TTFT ${last.ttft_s || 0}s)${compTag}`
      : (last.tok_per_s ? `${last.tok_per_s} tok/s${compTag}` : compTag);

    const baseEngramInput = $("engram-base-dir");
    if (baseEngramInput) {
      baseEngramInput.placeholder = st.default_base_engram_dir
        ? `自動検出済み (${st.default_base_engram_dir})`
        : "自動検出（同梱アダプタ）";
    }

    const kv = st.kv_cache || {};
    const kvPct = Math.round(Number(kv.hit_rate || 0) * 100);
    const kvText = kv.enabled === false
      ? "KV オフ"
      : `KV ${kvPct}% (${kv.prefix_hit_tokens || 0} tok | ${kv.slots_used || 0}/${kv.max_slots || 4})`;
    const kvCls = kv.enabled === false ? "pill pill-muted" : (kv.prefix_hit_tokens > 0 ? "pill pill-ok" : "pill pill-outline");
    ["rp-kv-badge", "eng-kv-badge"].forEach((bid) => {
      const bel = $(bid);
      if (bel) {
        bel.textContent = kvText;
        bel.className = kvCls;
      }
    });
    const kvEnEl = $("eng-kv-enabled");
    if (kvEnEl && document.activeElement !== kvEnEl && typeof kv.enabled === "boolean") {
      kvEnEl.checked = kv.enabled;
    }
    const kvInt8El = $("eng-kv-int8");
    if (kvInt8El && document.activeElement !== kvInt8El && typeof kv.compress_kv_int8 === "boolean") {
      kvInt8El.checked = kv.compress_kv_int8;
    }
    const upEl = $("eng-upstream-url");
    if (upEl && document.activeElement !== upEl) {
      upEl.value = st.upstream_provider === "external" ? st.upstream_openai_url : "";
    }

    $("eng-status-json").textContent = JSON.stringify(
      {
        state: st.state,
        model_id: st.model_id,
        model_format: st.model_format,
        upstream_openai_url: st.upstream_openai_url,
        lora_path: st.lora_path,
        lora_loops: st.lora_loops,
        engram_path: st.engram_path,
        default_base_engram_dir: st.default_base_engram_dir,
        compaction: st.compaction,
        kv_cache: st.kv_cache,
        hybrid_engine: st.hybrid_engine,
        apple_hybrid: st.apple_hybrid,
        last_gen_stats: st.last_gen_stats,
        last_error: st.last_error,
      },
      null,
      2
    );

    const mapEl = $("layer-map");
    mapEl.innerHTML = "";
    const rows = st.layer_map || [];
    if (!rows.length) {
      mapEl.innerHTML = '<div class="muted" style="grid-column: 1 / -1;">モデル読み込み後に 52 層の配置を表示します。</div>';
    } else {
      for (const r of rows) {
        const tile = document.createElement("div");
        let bg = "sw-mamba";
        if (r.type === "attention" || r.type === "full_attention") bg = "sw-attn";
        else if (r.type === "moe") bg = r.placement === "gpu" ? "sw-gpu" : "sw-cpu";
        tile.className = `layer-tile ${bg}${r.engram_hook ? " engram" : ""}`;
        tile.textContent = String(r.layer);
        tile.title = `Layer ${r.layer}: ${r.type} (${r.placement})${r.engram_hook ? " + Engram" : ""}`;
        mapEl.appendChild(tile);
      }
    }
  }

  async function refreshStatus() {
    try {
      const st = await apiJson("/api/status");
      renderStatus(st);
    } catch (_e) {
      // ignore polling hiccup
    }
  }

  function renderPresets() {
    const grid = $("preset-grid");
    grid.innerHTML = "";
    const cur = $("eng-model-id").value.trim();
    for (const p of state.presets) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `preset-card${p.hf_repo_id === cur ? " selected" : ""}${p.runtime !== "edama_hybrid" ? " external" : ""}`;
      btn.innerHTML = `
        <div class="preset-title">${p.label}</div>
        <div class="preset-meta">${p.format_label} | ${p.disk_gib} GiB | 推奨 ${p.recommended_min_vram_gib} GiB+</div>
        <div class="preset-desc">${p.summary}</div>
      `;
      btn.addEventListener("click", () => {
        $("eng-model-id").value = p.hf_repo_id;
        $("lmstudio-model").value = "";
        $("download-gguf").classList.add("hidden");
        renderPresets();
      });
      grid.appendChild(btn);
    }

    const tierSel = $("eng-vram-tier");
    if (!tierSel.options.length) {
      for (const t of state.vramTiers) {
        const opt = document.createElement("option");
        opt.value = t.id;
        opt.textContent = t.label;
        if (t.id === "8gb") opt.selected = true;
        tierSel.appendChild(opt);
      }
    }

    const tplBar = $("novel-template-bar");
    tplBar.innerHTML = "";
    for (const tpl of state.novelTemplates) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.textContent = tpl.label;
      chip.addEventListener("click", () => {
        $("novel-system").value = tpl.system;
        $("novel-prompt").value = tpl.prompt;
      });
      tplBar.appendChild(chip);
    }
    if (state.novelTemplates.length && !$("novel-system").value) {
      $("novel-system").value = state.novelTemplates[0].system;
      $("novel-prompt").value = state.novelTemplates[0].prompt;
    }
  }

  function renderNovel() {
    const empty = $("novel-empty");
    const box = $("novel-chapters");
    box.innerHTML = "";
    let totalChars = 0;
    state.chapters.forEach((ch, i) => {
      totalChars += ch.length;
      const div = document.createElement("div");
      div.className = "chapter-block";
      const meta = document.createElement("div");
      meta.className = "chapter-meta";
      meta.textContent = `第 ${i + 1} 節（${ch.length} 文字）`;
      const body = document.createElement("div");
      body.className = "chapter-body";
      body.textContent = ch;
      div.appendChild(meta);
      div.appendChild(body);
      box.appendChild(div);
    });
    const streamEl = $("novel-stream");
    totalChars += streamEl.classList.contains("hidden") ? 0 : streamEl.textContent.length;
    empty.classList.toggle("hidden", state.chapters.length > 0 || !streamEl.classList.contains("hidden"));
    $("novel-char-count").textContent = `${totalChars} 文字`;
    $("novel-chapter-count").textContent = `${state.chapters.length} 章`;
  }

  function setStreamingUi(active) {
    state.isStreaming = active;
    $("btn-novel-abort").classList.toggle("hidden", !active);
    $("btn-rp-abort").classList.toggle("hidden", !active);
    ["btn-novel-plan", "btn-novel-write-plot", "btn-novel-write-direct", "btn-novel-continue", "btn-rp-send"].forEach(
      (id) => {
        $(id).disabled = active;
      }
    );
  }

  async function runNovelPlan() {
    setStreamingUi(true);
    $("novel-plot").value = "";
    try {
      await consumeSse(
        "/api/novel/plan",
        {
          system: $("novel-system").value,
          prompt: $("novel-prompt").value,
          temperature: Number($("novel-temp").value),
          repetition_penalty: 1.05,
          max_tokens: 360,
        },
        (ev) => {
          if (ev.type === "think_delta" || ev.type === "content_delta") {
            $("novel-plot").value += ev.text;
          } else if (ev.type === "error") {
            throw new Error(ev.error);
          } else if (ev.type === "done") {
            showToast(`構成案を生成しました（${ev.stats?.tok_per_s || 0} tok/s）`);
          }
        }
      );
    } catch (err) {
      showToast(`構成エラー: ${err.message}`, 5000);
    } finally {
      setStreamingUi(false);
      refreshStatus();
    }
  }

  async function runNovelWrite({ usePlot = false, isContinue = false } = {}) {
    setStreamingUi(true);
    const streamEl = $("novel-stream");
    streamEl.textContent = "";
    streamEl.classList.remove("hidden");
    renderNovel();
    try {
      let finalText = "";
      await consumeSse(
        "/api/novel/write",
        {
          system: $("novel-system").value,
          prompt: $("novel-prompt").value,
          plot: usePlot ? $("novel-plot").value.trim() : null,
          previous_chapters: isContinue ? state.chapters : [],
          enable_thinking: false,
          temperature: Number($("novel-temp").value),
          repetition_penalty: Number($("novel-rep").value),
          max_tokens: Number($("novel-max").value),
          ...samplingFields("novel"),
        },
        (ev) => {
          if (ev.type === "content_delta") {
            finalText += ev.text;
            streamEl.textContent = finalText;
            renderNovel();
          } else if (ev.type === "error") {
            throw new Error(ev.error);
          } else if (ev.type === "done") {
            const committed = (ev.content || finalText).trim();
            if (committed) state.chapters.push(committed);
            showToast(`執筆完了（${ev.stats?.completion_tokens || 0} tok / ${ev.stats?.tok_per_s || 0} tok/s）`);
          }
        }
      );
    } catch (err) {
      showToast(`執筆エラー: ${err.message}`, 5000);
    } finally {
      streamEl.textContent = "";
      streamEl.classList.add("hidden");
      setStreamingUi(false);
      renderNovel();
      refreshStatus();
    }
  }

  function downloadText(filename, content) {
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    // WKWebView and other browsers may consume the blob asynchronously.
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  }

  async function copyText(text) {
    const nativeClipboard = window.webkit?.messageHandlers?.edamaClipboard;
    if (nativeClipboard) {
      nativeClipboard.postMessage(text);
      return;
    }
    await navigator.clipboard.writeText(text);
  }

  function samplingFields(prefix) {
    return {
      min_p: Number($(`${prefix}-min-p`).value),
      dry_multiplier: Number($(`${prefix}-dry`).value),
      presence_penalty: Number($(`${prefix}-presence`).value),
    };
  }

  function rpMessageNode(m) {
    const div = document.createElement("div");
    div.className = `msg msg-${m.role}`;
    const role = document.createElement("div");
    role.className = "msg-role";
    role.textContent = m.role === "user" ? "あなた" : "キャラクター";
    div.appendChild(role);
    if (m.reasoning_content) {
      const th = document.createElement("div");
      th.className = "msg-think";
      th.textContent = m.reasoning_content;
      div.appendChild(th);
    }
    const body = document.createElement("div");
    body.textContent = m.content;
    div.appendChild(body);
    return div;
  }

  function renderRpMessages() {
    const box = $("rp-messages");
    box.querySelectorAll(".msg").forEach((n) => n.remove());
    $("rp-empty").classList.toggle("hidden", state.rpMessages.length > 0);
    box.append(...state.rpMessages.map(rpMessageNode));
    box.scrollTop = box.scrollHeight;
  }

  // Follows the reply only while the reader is at the end, so earlier lines stay readable during generation.
  function updateStreamingRpMessage(m) {
    const box = $("rp-messages");
    const atEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 64;
    box.lastElementChild.replaceWith(rpMessageNode(m));
    if (atEnd) box.scrollTop = box.scrollHeight;
  }

  async function sendRpTurn(retry = false) {
    if (!retry) {
      const text = $("rp-input").value.trim();
      if (!text) return;
      state.rpMessages.push({ role: "user", content: text });
      $("rp-input").value = "";
    } else if (state.rpMessages.length && state.rpMessages[state.rpMessages.length - 1].role === "assistant") {
      state.rpMessages.pop();
    }
    const pending = { role: "assistant", content: "", reasoning_content: "" };
    state.rpMessages.push(pending);
    renderRpMessages();
    setStreamingUi(true);
    try {
      const payloadMsgs = [
        { role: "system", content: $("rp-system").value.trim() },
        ...state.rpMessages
          .slice(0, -1)
          .filter((m) => m.role !== "assistant" || (m.content && m.content.trim()))
          .map((m) => ({ role: m.role, content: m.content })),
      ];
      await consumeSse(
        "/api/rp/chat",
        {
          messages: payloadMsgs,
          enable_thinking: $("rp-thinking").checked,
          temperature: Number($("rp-temp").value),
          repetition_penalty: Number($("rp-rep").value || 1.06),
          max_tokens: Number($("rp-max").value),
          ...samplingFields("rp"),
        },
        (ev) => {
          if (ev.type === "think_delta") {
            pending.reasoning_content += ev.text;
            updateStreamingRpMessage(pending);
          } else if (ev.type === "content_delta") {
            pending.content += ev.text;
            updateStreamingRpMessage(pending);
          } else if (ev.type === "error") {
            throw new Error(ev.error);
          } else if (ev.type === "done") {
            if (ev.content) pending.content = ev.content;
            if (ev.reasoning_content) pending.reasoning_content = ev.reasoning_content;
            updateStreamingRpMessage(pending);
            if (ev.stats?.compacted) {
              showToast(`文脈を自動圧縮しました (${ev.stats.raw_prompt_tokens}→${ev.stats.prompt_tokens} tok / 退避 ${ev.stats.evicted_turns} ターン)`, 4000);
            }
          }
        }
      );
    } catch (err) {
      state.rpMessages.pop();
      renderRpMessages();
      showToast(`対話エラー: ${err.message}`, 5000);
    } finally {
      setStreamingUi(false);
      refreshStatus();
    }
  }

  function renderCharacters(items) {
    state.characters = items || [];
    const sel = $("rp-char-select");
    const prev = sel.value;
    sel.innerHTML = '<option value="">（カスタム設定）</option>';
    for (const c of state.characters) {
      const opt = document.createElement("option");
      opt.value = c.slug;
      opt.textContent = `${c.name} (${c.slug})`;
      if (c.slug === prev) opt.selected = true;
      sel.appendChild(opt);
    }
  }

  async function init() {
    document.querySelectorAll(".tab").forEach((b) => {
      b.addEventListener("click", () => {
        switchTab(b.dataset.tab);
        if (b.dataset.tab === "cache") refreshModelCache();
      });
    });

    const origin = window.location.origin;
    $("api-base-url").textContent = `${origin}/v1`;
    $("api-curl-box").textContent =
      `curl ${origin}/v1/chat/completions \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"model":"edama-studio","stream":true,"messages":[{"role":"system","content":"あなたは自由な設定のオリジナルキャラクターです。"},{"role":"user","content":"こんばんは。"}]}'`;

    $("engram-lore-json").value = JSON.stringify(DEFAULT_LORE, null, 2);

    const presetsData = await apiJson("/api/presets");
    state.presets = presetsData.models || [];
    state.vramTiers = presetsData.vram_tiers || [];
    const initialStatus = await apiJson("/api/status");
    if (initialStatus.gpu?.backend === "mps") {
      $("apple-panel").classList.remove("hidden");
      $("apple-mode").addEventListener("change", updateAppleOptions);
      updateAppleOptions();
      state.vramTiers.push({ id: "experts-cpu", label: "Expert は CPU（GPU 併用）", vram_budget_gib: 0 });
    }
    state.novelTemplates = presetsData.novel_templates || [];
    renderPresets();

    let cachePlan = null;
    const cacheSize = (n) => n == null ? "不明" : n >= 1024 ** 3 ? `${(n / 1024 ** 3).toFixed(2)} GiB` : `${(n / 1024 ** 2).toFixed(1)} MiB`;
    async function confirmCacheDelete(selection) {
      try {
        const plan = await apiJson("/api/model-cache/plan", { method: "POST", body: JSON.stringify(selection) });
        cachePlan = plan;
        $("cache-confirm-name").textContent = plan.filename ? `${plan.repo_id} / ${plan.filename}${plan.revision ? ` (${plan.revision.slice(0, 12)})` : "（未完了）"}` : `${plan.repo_id} の全バージョン`;
        $("cache-confirm-size").textContent = `解放できる容量の推定: ${cacheSize(plan.reclaimable_bytes)}`;
        $("cache-confirm").showModal();
      } catch (err) { showToast(`キャッシュ確認エラー: ${err.message}`, 6000); }
    }
    async function refreshModelCache() {
      $("cache-status").textContent = "キャッシュを確認しています…";
      try {
        const data = await apiJson("/api/model-cache");
        $("cache-location").textContent = `保存先: ${data.cache_dir}`;
        $("cache-status").textContent = data.models.length ? `${data.models.length} 件のモデル${data.warnings ? `（読み取れない項目 ${data.warnings} 件）` : ""}` : data.warnings ? `読み取れない項目が ${data.warnings} 件あります。` : "モデルキャッシュはありません。";
        const list = $("cache-models");
        list.replaceChildren();
        for (const model of data.models) {
          const card = document.createElement("article");
          card.className = "cache-model";
          const heading = document.createElement("div");
          heading.className = "row-between";
          const title = document.createElement("strong");
          title.textContent = model.repo_id;
          const button = document.createElement("button");
          button.type = "button";
          button.className = "btn btn-danger btn-sm";
          button.textContent = "モデル全体を削除";
          button.addEventListener("click", () => confirmCacheDelete({ repo_id: model.repo_id, kind: "repo" }));
          heading.appendChild(title);
          if (model.can_delete_repo) heading.appendChild(button);
          const meta = document.createElement("p");
          meta.className = "hint";
          meta.textContent = `モデルの合計 ${cacheSize(model.size_bytes)} · 解放見込み ${cacheSize(model.reclaimable_bytes)} · ${model.revisions} バージョン · ${model.files} ファイル`;
          card.append(heading, meta);
          for (const file of model.gguf_files) {
            const row = document.createElement("div");
            row.className = "row-between cache-file";
            const label = document.createElement("span");
            label.textContent = `${file.filename} · ${cacheSize(file.size_bytes)} · ${file.revision.slice(0, 12)}`;
            const remove = document.createElement("button");
            remove.type = "button";
            remove.className = "btn btn-ghost btn-sm";
            remove.textContent = "この GGUF を削除";
            remove.addEventListener("click", () => confirmCacheDelete({ repo_id: model.repo_id, kind: "file", revision: file.revision, filename: file.filename }));
            const use = document.createElement("button");
            use.className = "btn btn-ghost btn-sm";
            use.textContent = "内蔵エンジンで使う";
            use.addEventListener("click", () => window.selectGGUF(file.path));
            row.append(label, use);
            if (data.file_deletion) row.appendChild(remove);
            card.appendChild(row);
          }
          for (const file of model.partial_files) {
            const row = document.createElement("div");
            row.className = "row-between cache-file";
            const label = document.createElement("span");
            label.textContent = `未完了: ${file.filename} · ${cacheSize(file.size_bytes)}`;
            const remove = document.createElement("button");
            remove.type = "button";
            remove.className = "btn btn-ghost btn-sm";
            remove.textContent = "未完了ファイルを削除";
            remove.addEventListener("click", () => confirmCacheDelete({ repo_id: model.repo_id, kind: "partial", filename: file.filename }));
            row.append(label, remove);
            card.appendChild(row);
          }
          list.appendChild(card);
        }
      } catch (err) { $("cache-status").textContent = `一覧を取得できません: ${err.message}`; }
    }
    $("btn-cache-refresh").addEventListener("click", refreshModelCache);
    $("btn-cache-cancel").addEventListener("click", () => { cachePlan = null; $("cache-confirm").close(); });
    $("cache-confirm").addEventListener("cancel", () => { cachePlan = null; });
    $("btn-cache-delete").addEventListener("click", async () => {
      if (!cachePlan) return;
      $("btn-cache-delete").disabled = true;
      try {
        const result = await apiJson("/api/model-cache/delete", { method: "POST", body: JSON.stringify({ token: cachePlan.token }) });
        $("cache-confirm").close();
        showToast(`削除しました（解放見込み ${cacheSize(result.estimated_freed_bytes)}）`, 5000);
      } catch (err) {
        $("cache-confirm").close();
        showToast(`削除エラー: ${err.message}`, 7000);
      } finally {
        cachePlan = null;
        $("btn-cache-delete").disabled = false;
        await refreshModelCache();
      }
    });

    async function refreshLmStudioModels() {
      const select = $("lmstudio-model");
      const previous = select.value;
      $("lmstudio-status").textContent = "LM Studio のモデルを確認しています…";
      try {
        const data = await apiJson("/api/lmstudio/models");
        select.replaceChildren(new Option("プリセットまたはモデル ID を使う", ""));
        for (const model of data.models) {
          const size = model.size_bytes == null ? "" : ` · ${(model.size_bytes / 1024 ** 3).toFixed(2)} GiB`;
          const format = [model.format, model.quantization].filter(Boolean).join(" / ");
          const option = new Option(`${model.name} (${format}${size})`, model.path);
          option.dataset.key = model.key;
          select.add(option);
        }
        if ([...select.options].some(option => option.value === previous)) select.value = previous;
        $("lmstudio-status").textContent = data.models.length ? `${data.models.length} 件の保存済みモデル` : "LM Studio に保存済みのモデルはありません。";
      } catch (err) {
        select.replaceChildren(new Option("プリセットまたはモデル ID を使う", ""));
        $("lmstudio-status").textContent = err.message;
      }
    }
    $("btn-lmstudio-refresh").addEventListener("click", refreshLmStudioModels);
    $("lmstudio-model").addEventListener("change", () => {
      const option = $("lmstudio-model").selectedOptions[0];
      if (option?.value) {
        $("eng-model-id").value = option.dataset.key;
        $("download-gguf").classList.add("hidden");
        renderPresets();
      }
    });
    window.selectGGUF = (path) => {
      switchTab("engine");
      const field = $("eng-model-id");
      field.value = path;
      field.dispatchEvent(new Event("input"));
      renderPresets();
      field.focus();
      field.setSelectionRange(path.length, path.length);
      showToast("GGUF を選択しました。「モデルを読み込む」を押してください。");
    };
    const picker = window.webkit?.messageHandlers?.edamaGGUF;
    if (picker) {
      $("btn-gguf").classList.remove("hidden");
      $("btn-gguf").addEventListener("click", () => picker.postMessage(""));
    }

    const charData = await apiJson("/api/characters");
    renderCharacters(charData.characters);
    await refreshStatus();
    setInterval(refreshStatus, 4000);
    let downloadBusy = false;
    let selectedRepo = "";
    function bytes(n) {
      return n == null ? "不明" : `${(n / (1024 ** 3)).toFixed(2)} GiB`;
    }
    async function refreshDownload() {
      if (downloadBusy) return;
      try {
        const job = await apiJson("/api/downloads");
        const active = ["starting", "downloading", "cancelling"].includes(job.status);
        $("btn-download").disabled = active || downloadBusy;
        $("btn-download-file").disabled = active || downloadBusy;
        $("btn-download-cancel").classList.toggle("hidden", !active);
        $("btn-download-cancel").disabled = job.status === "cancelling";
        const progress = $("download-progress");
        progress.classList.toggle("hidden", !active);
        if (active && job.bytes_total && job.bytes_done != null) {
          progress.max = job.bytes_total;
          progress.value = Math.min(job.bytes_done, job.bytes_total);
        } else if (active && job.total_files && job.files_done != null) {
          progress.max = job.total_files;
          progress.value = Math.min(job.files_done, job.total_files);
        } else {
          progress.removeAttribute("value");
        }
        const messages = {
          idle: "", starting: "モデル情報を確認しています…", cancelling: "中止しています…",
          cancelled: "中止しました。再度ダウンロードすると、取得済みファイルを再利用します。",
          failed: `エラー: ${job.error || "ダウンロードに失敗しました。"}`,
          completed: `ダウンロード完了: ${job.path || ""}`,
          downloading: `ダウンロード中: ${job.repo} / ${job.files_done || 0} / ${job.total_files || "?"} ファイル${job.bytes_total ? `（${bytes(job.bytes_done)} / ${bytes(job.bytes_total)}）` : ""}。全体 ${bytes(job.total_bytes)}、取得予定 ${bytes(job.remaining_bytes)}、空き ${bytes(job.free_bytes)}`,
        };
        const use = $("btn-downloaded-gguf");
        use.classList.toggle("hidden", !(job.status === "completed" && job.filename && job.path));
        use.onclick = () => window.selectGGUF(job.path);
        $("download-status").textContent = messages[job.status] || "";
      } catch (_) { /* Retry on the next poll. */ }
    }
    async function startDownload(repo, filename = null) {
      await apiJson("/api/downloads/start", { method: "POST", body: JSON.stringify({ model_id: repo, filename }) });
      $("download-gguf").classList.add("hidden");
    }
    $("eng-model-id").addEventListener("input", () => { $("download-gguf").classList.add("hidden"); $("lmstudio-model").value = ""; });
    $("btn-download").addEventListener("click", async () => {
      const repo = $("eng-model-id").value.trim();
      downloadBusy = true;
      $("btn-download").disabled = true;
      $("download-status").textContent = "モデル情報を確認しています…";
      try {
        const result = await apiJson("/api/downloads/files", { method: "POST", body: JSON.stringify({ model_id: repo }) });
        if ($("eng-model-id").value.trim() !== repo) {
          showToast("モデルが変更されたため、もう一度ダウンロードを選択してください。");
          return;
        }
        if (result.files.length) {
          selectedRepo = result.repo;
          const select = $("download-file");
          select.replaceChildren();
          for (const file of result.files) {
            const option = document.createElement("option");
            option.value = file.name;
            option.textContent = `${file.name} (${bytes(file.size)})`;
            select.appendChild(option);
          }
          $("download-gguf").classList.remove("hidden");
        } else {
          await startDownload(repo);
        }
      } catch (err) { showToast(`ダウンロードエラー: ${err.message}`, 6000); }
      finally { downloadBusy = false; await refreshDownload(); }
    });
    $("btn-download-file").addEventListener("click", async () => {
      downloadBusy = true;
      try { await startDownload(selectedRepo, $("download-file").value); }
      catch (err) { showToast(`ダウンロードエラー: ${err.message}`, 6000); }
      finally { downloadBusy = false; await refreshDownload(); }
    });
    $("btn-download-cancel").addEventListener("click", async () => {
      try { await apiJson("/api/downloads/cancel", { method: "POST", body: "{}" }); await refreshDownload(); }
      catch (err) { showToast(`中止エラー: ${err.message}`, 6000); }
    });
    await refreshDownload();
    setInterval(refreshDownload, 1500);

    $("btn-novel-plan").addEventListener("click", runNovelPlan);
    $("btn-novel-write-plot").addEventListener("click", () => runNovelWrite({ usePlot: true }));
    $("btn-novel-write-direct").addEventListener("click", () => runNovelWrite({ usePlot: false }));
    $("btn-novel-continue").addEventListener("click", () => runNovelWrite({ usePlot: false, isContinue: true }));
    $("btn-novel-clear-plot").addEventListener("click", () => ($("novel-plot").value = ""));
    $("btn-novel-reset").addEventListener("click", () => {
      state.chapters = [];
      renderNovel();
    });
    $("btn-toggle-vertical").addEventListener("click", () => {
      const m = $("novel-manuscript");
      const v = m.classList.toggle("vertical");
      $("btn-toggle-vertical").textContent = v ? "横書き表示" : "縦書き表示";
    });
    $("btn-novel-export-md").addEventListener("click", () => {
      const md = state.chapters.map((c, i) => `## 第 ${i + 1} 節\n\n${c}`).join("\n\n---\n\n");
      downloadText("edama_novel.md", md);
    });
    $("btn-novel-export-txt").addEventListener("click", () => {
      downloadText("edama_novel.txt", state.chapters.join("\n\n"));
    });

    const abortFn = () => apiJson("/api/abort", { method: "POST", body: "{}" }).catch(() => {});
    $("btn-novel-abort").addEventListener("click", abortFn);
    $("btn-rp-abort").addEventListener("click", abortFn);

    $("btn-rp-send").addEventListener("click", () => sendRpTurn(false));
    $("btn-rp-retry").addEventListener("click", () => sendRpTurn(true));
    $("btn-rp-clear").addEventListener("click", () => {
      state.rpMessages = [];
      renderRpMessages();
    });
    const compactSel = $("rp-compact-mode");
    if (compactSel) {
      compactSel.addEventListener("change", async () => {
        const [mode, maxRaw] = compactSel.value.split(":");
        try {
          await apiJson("/api/compaction", {
            method: "POST",
            body: JSON.stringify({
              enabled: mode !== "off",
              mode,
              rp_max_input_tokens: Number(maxRaw || 4096),
            }),
          });
          showToast(mode === "off" ? "文脈圧縮をオフにしました" : `文脈圧縮を更新しました (${mode} / ${maxRaw} tok)`);
          refreshStatus();
        } catch (err) {
          showToast(`圧縮設定エラー: ${err.message}`, 5000);
        }
      });
    }
    const compactBtn = $("btn-rp-compact-llm");
    if (compactBtn) {
      compactBtn.addEventListener("click", async () => {
        if (state.rpMessages.length < 4) {
          showToast("要約圧縮するには 4 ターン以上の会話が必要です");
          return;
        }
        compactBtn.disabled = true;
        showToast("古い会話を要約圧縮しています...", 5000);
        try {
          const payloadMsgs = [
            { role: "system", content: $("rp-system").value.trim() },
            ...state.rpMessages.map((m) => ({ role: m.role, content: m.content })),
          ];
          const res = await apiJson("/api/rp/compact", {
            method: "POST",
            body: JSON.stringify({ messages: payloadMsgs, keep_recent_turns: 6 }),
          });
          if (Array.isArray(res.messages)) {
            state.rpMessages = res.messages;
            renderRpMessages();
          }
          showToast(`要約圧縮完了（退避 ${res.stats?.evicted_turns || 0} ターン）`, 4500);
          refreshStatus();
        } catch (err) {
          showToast(`要約圧縮エラー: ${err.message}`, 5000);
        } finally {
          compactBtn.disabled = false;
        }
      });
    }
    $("rp-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        sendRpTurn(false);
      }
    });

    $("rp-char-select").addEventListener("change", () => {
      const c = state.characters.find((x) => x.slug === $("rp-char-select").value);
      if (!c) return;
      $("rp-slug").value = c.slug;
      $("rp-system").value = c.system_prompt || "";
      $("rp-lora-path").value = c.lora_dir || "";
      $("rp-engram-path").value = c.engram_dir || "";
      if (c.lore) $("engram-lore-json").value = JSON.stringify(c.lore, null, 2);
    });

    $("btn-rp-apply-adapters").addEventListener("click", async () => {
      try {
        const st = await apiJson("/api/adapters", {
          method: "POST",
          body: JSON.stringify({
            lora_path: $("rp-lora-path").value.trim(),
            engram_path: $("rp-engram-path").value.trim(),
          }),
        });
        renderStatus(st);
        showToast("アダプタを切り替えました");
      } catch (err) {
        showToast(`切替エラー: ${err.message}`, 5000);
      }
    });

    $("btn-rp-import").addEventListener("click", async () => {
      const input = $("rp-file-input");
      if (!input.files.length) {
        showToast("ファイルを選択してください");
        return;
      }
      const files = [];
      for (const f of input.files) {
        files.push({ name: f.name, content: await f.text() });
      }
      try {
        const res = await apiJson("/api/characters/import", {
          method: "POST",
          body: JSON.stringify({ slug: $("rp-slug").value.trim() || "my_character", files }),
        });
        renderCharacters(res.characters);
        const box = $("rp-import-report");
        box.textContent = JSON.stringify(res.dataset_report || res.lore_summary || res.classified, null, 2);
        box.classList.remove("hidden");
        showToast("インポートと品質チェックが完了しました");
      } catch (err) {
        showToast(`インポートエラー: ${err.message}`, 5000);
      }
    });

    $("btn-rp-train-lora").addEventListener("click", async () => {
      try {
        const job = await apiJson("/api/characters/train-lora", {
          method: "POST",
          body: JSON.stringify({ slug: $("rp-slug").value.trim() || "my_character", lora_loops: 3, max_steps: 120 }),
        });
        const box = $("rp-job-log");
        box.textContent = JSON.stringify(job, null, 2);
        box.classList.remove("hidden");
        showToast(`Looped LoRA 学習を開始しました (${job.job_id})`);
      } catch (err) {
        showToast(`学習開始エラー: ${err.message}`, 5000);
      }
    });

    $("btn-rp-check-jobs").addEventListener("click", async () => {
      const res = await apiJson("/api/jobs");
      const box = $("rp-job-log");
      box.textContent = JSON.stringify(res.jobs, null, 2);
      box.classList.remove("hidden");
    });

    $("btn-engram-edit").addEventListener("click", async () => {
      try {
        const loreData = JSON.parse($("engram-lore-json").value);
        const stepsRaw = $("engram-steps").value.trim();
        const lrRaw = $("engram-lr").value.trim();
        const res = await apiJson("/api/rp/engram-edit", {
          method: "POST",
          body: JSON.stringify({
            lore_data: loreData,
            base_engram_dir: $("engram-base-dir").value.trim() || null,
            output_name: $("engram-out-name").value.trim() || "custom_engram",
            steps: stepsRaw ? Number(stepsRaw) : null,
            lr: lrRaw ? Number(lrRaw) : null,
          }),
        });
        const box = $("engram-report");
        box.textContent = JSON.stringify(res.report, null, 2);
        box.classList.remove("hidden");
        $("rp-engram-path").value = res.output_dir;
        renderStatus(res.status);
        showToast(`記憶を定着しました (best_step=${res.report.best_step}, rolled_back=${res.report.rolled_back})`);
      } catch (err) {
        showToast(`EngramEdit エラー: ${err.message}`, 5000);
      }
    });

    $("btn-eng-load").addEventListener("click", async () => {
      const tier = state.vramTiers.find((t) => t.id === $("eng-vram-tier").value) || {};
      const thRaw = $("eng-threads").value.trim();
      const lmModel = $("lmstudio-model").value;
      const preset = state.presets.find(p => p.hf_repo_id === $("eng-model-id").value.trim());
      let modelId = $("eng-model-id").value.trim();
      if (!lmModel && (preset?.runtime === "gguf_external" || /-gguf$/i.test(modelId))) {
        try {
          const cache = await apiJson("/api/model-cache");
          const files = cache.models.find(m => m.repo_id.toLowerCase() === modelId.toLowerCase())?.gguf_files || [];
          if (!files.length) return showToast("先に「モデルをダウンロード」で GGUF を取得してください。", 6000);
          if (files.length > 1) {
            switchTab("cache");
            await refreshModelCache();
            return showToast("使用する GGUF の「内蔵エンジンで使う」を押してください。", 6000);
          }
          modelId = files[0].path;
        } catch (err) { return showToast(err.message, 6000); }
      }
      const localGGUF = !lmModel && /[.]gguf$/i.test(modelId);
      const appleMode = localGGUF ? $("apple-mode").value : "standard";
      if (appleMode !== "standard" && $("eng-cpu-only").checked) return showToast("「CPU のみで実行」を解除してください。");
      if (localGGUF && !$("apple-prefix").classList.contains("hidden") && !$("apple-layers").reportValidity()) return;
      showToast(localGGUF ? "内蔵 llama.cpp で GGUF を読み込んでいます…" : lmModel ? "LM Studio でモデルを読み込んでいます…" : "モデルを読み込んでいます（初回はダウンロードが発生します）", 6000);
      $("btn-eng-load").disabled = true;
      try {
        const st = await apiJson("/api/load", {
          method: "POST",
          body: JSON.stringify({
            model_id: modelId,
            apple_mode: appleMode,
            apple_cpu_layers: Number($("apple-layers").value || 4),
            vram_budget_gib: tier.vram_budget_gib,
            lora_path: $("eng-lora").value.trim() || null,
            engram_path: $("eng-engram").value.trim() || null,
            engram_cpu_offload: $("eng-offload-engram").checked,
            cpu_moe_threads: thRaw ? Number(thRaw) : null,
            cpu_only: $("eng-cpu-only").checked,
            use_ane: $("eng-use-ane").checked,
            lm_studio_model: lmModel || null,
          }),
        });
        renderStatus(st);
        showToast("モデルの読み込みが完了しました");
      } catch (err) {
        showToast(`読込エラー: ${err.message}`, 6000);
        refreshStatus();
      } finally {
        $("btn-eng-load").disabled = false;
      }
    });

    $("btn-eng-unload").addEventListener("click", async () => {
      const st = await apiJson("/api/unload", { method: "POST", body: "{}" });
      renderStatus(st);
      showToast("モデルをアンロードしました");
    });

    $("btn-eng-refresh").addEventListener("click", refreshStatus);

    const clearKvFn = async () => {
      try {
        const res = await apiJson("/api/kv-cache", {
          method: "POST",
          body: JSON.stringify({ action: "clear" }),
        });
        if (res.status) renderStatus(res.status);
        showToast("KV・SSM プレフィックスキャッシュを消去しました");
      } catch (err) {
        showToast(`KVクリアエラー (${err.message})`, 5000);
      }
    };
    if ($("btn-rp-clear-kv")) $("btn-rp-clear-kv").addEventListener("click", clearKvFn);
    if ($("btn-eng-clear-kv")) $("btn-eng-clear-kv").addEventListener("click", clearKvFn);

    const updateKvCfgFn = async () => {
      try {
        const res = await apiJson("/api/kv-cache", {
          method: "POST",
          body: JSON.stringify({
            enabled: $("eng-kv-enabled").checked,
            compress_kv_int8: $("eng-kv-int8").checked,
          }),
        });
        if (res.status) renderStatus(res.status);
        showToast("KV キャッシュ設定を更新しました");
      } catch (err) {
        showToast(`KV設定エラー (${err.message})`, 5000);
      }
    };
    if ($("eng-kv-enabled")) $("eng-kv-enabled").addEventListener("change", updateKvCfgFn);
    if ($("eng-kv-int8")) $("eng-kv-int8").addEventListener("change", updateKvCfgFn);

    if ($("btn-eng-apply-upstream")) {
      $("btn-eng-apply-upstream").addEventListener("click", async () => {
        try {
          const rawUrl = $("eng-upstream-url").value.trim();
          const res = await apiJson("/api/upstream", {
            method: "POST",
            body: JSON.stringify({ upstream_openai_url: rawUrl || null }),
          });
          if (res.status) renderStatus(res.status);
          showToast(res.upstream_openai_url ? `外部 llama-server を設定しました (${res.upstream_openai_url})` : "外部 llama-server を解除しました");
        } catch (err) {
          showToast(`URL設定エラー (${err.message})`, 5000);
        }
      });
    }
    if ($("btn-eng-clear-upstream")) {
      $("btn-eng-clear-upstream").addEventListener("click", async () => {
        try {
          $("eng-upstream-url").value = "";
          const res = await apiJson("/api/upstream", {
            method: "POST",
            body: JSON.stringify({ upstream_openai_url: null }),
          });
          if (res.status) renderStatus(res.status);
          showToast("外部 llama-server を解除しました");
        } catch (err) {
          showToast(`解除エラー (${err.message})`, 5000);
        }
      });
    }

    $("btn-open-howto").addEventListener("click", async () => {
      $("howto-modal").classList.remove("hidden");
      if (!state.howtoText) {
        const res = await fetch("/api/docs/AI_AGENT_HOWTO_JA.md");
        state.howtoText = await res.text();
        $("howto-preview").textContent = state.howtoText;
      }
    });
    $("btn-close-howto").addEventListener("click", () => $("howto-modal").classList.add("hidden"));
    $("btn-copy-prompt").addEventListener("click", async () => {
      const p = "この AI_AGENT_HOWTO_JA.md の指示に従って、edama-petit-0.1-31b-a3b 日本語ロールプレイ特化モデル向けの「オリジナルキャラクター LoRA 用口調データセット」と「EngramEdit 用記憶パッチ」を作ってください。\nまずは質問プロトコルのラウンド 1 から私に質問を始めてください。";
      await copyText(p);
      showToast("開始プロンプトをコピーしました");
    });
    $("btn-copy-howto").addEventListener("click", async () => {
      if (state.howtoText) {
        await copyText(state.howtoText);
        showToast("AI_AGENT_HOWTO_JA.md をコピーしました");
      }
    });
  }

  init().catch((err) => showToast(`初期化エラー: ${err.message}`, 6000));
})();
