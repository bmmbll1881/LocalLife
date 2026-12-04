const decisionStorage = "locallife.decision";
const decisionPage = "/decision.html";
const decisionPrompts = [
  { icon: "cup-hot", label: "两人吃火锅", text: "两个人想吃火锅，人均预算 100 元，有什么推荐？" },
  { icon: "people", label: "朋友聚餐", text: "四个人想找中餐馆聚餐，人均预算 120 元，有什么推荐？" },
  { icon: "wallet2", label: "人均预算 50 元", text: "两个人想找餐馆，人均预算 50 元，有什么推荐？" },
];

function fen(value) {
  if (value === "") return null;
  const match = /^(\d+)(?:\.(\d{1,2}))?$/.exec(value);
  if (!match) throw new Error("金额最多填写两位小数。");
  const cents = Number(match[1]) * 100 + Number((match[2] || "").padEnd(2, "0"));
  if (!Number.isSafeInteger(cents) || cents > 1000000000) {
    throw new Error("金额不能超过 1000 万元。");
  }
  return cents;
}

function editableProfile(profile = {}) {
  return {
    category: profile.category ?? "",
    budget: profile.budget_per_person_fen == null ? "" : (profile.budget_per_person_fen / 100).toFixed(2),
    radius: profile.radius_m ?? "",
    dietary: profile.dietary_preferences ?? "",
  };
}

function restoredTurns(detail, lastMessage) {
  const latest = detail.result;
  const history = (detail.history || []).map((turn) => ({
    index: turn.turn_index,
    reply: turn.turn_index === latest?.turn_index ? latest : turn.result,
    text: turn.user_text || (lastMessage?.turnIndex === turn.turn_index ? lastMessage.text : ""),
  }));
  if (latest && !history.some((turn) => turn.index === latest.turn_index)) {
    history.push({
      index: latest.turn_index,
      reply: latest,
      text: lastMessage?.turnIndex === latest.turn_index ? lastMessage.text : "",
    });
  }
  return history;
}

async function decisionRequest(path, options = {}, timeout = 35000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    const response = await fetch(path, {
      ...options,
      headers: { Authorization: `Bearer ${sessionStorage.getItem("token")}`, ...options.headers },
      signal: controller.signal,
    });
    if (response.status === 401) {
      sessionStorage.removeItem("token");
      location.replace(`/login.html?next=${encodeURIComponent(decisionPage)}`);
      throw new Error("登录已过期，请重新登录。");
    }
    if (response.status === 204) return null;
    const payload = await response.json().catch((error) => {
      if (controller.signal.aborted) throw error;
      return null;
    });
    if (!response.ok || !payload?.success) {
      const message = payload?.errorMsg || "服务暂时不可用，请重试。";
      const code = response.headers.get("X-LocalLife-Agent-Error");
      const traceId = payload?.traceId || response.headers.get("X-Trace-Id") || "";
      const budgetTimeout = response.status === 504 && code === "timeout";
      let guidance = "";
      if (code === "max_turns_exceeded") guidance = "请开始新会话。";
      else if (budgetTimeout) guidance = "请调整条件后重新提交。";
      else if (code === "idempotency_conflict" || code === "idempotency_expired") guidance = "请重新提交条件。";
      else if (code === "memory_changed") guidance = "";
      else if (response.status === 504) guidance = "本轮结果待确认，可重试提交以恢复结果。";
      else if (response.status === 409) guidance = "可以重试本轮。";
      const error = new Error(guidance ? `${message} ${guidance}` : message);
      error.status = response.status;
      error.code = code;
      error.traceId = traceId;
      error.budgetTimeout = budgetTimeout;
      throw error;
    }
    return payload.data;
  } catch (error) {
    if (controller.signal.aborted) throw new Error("等待结果超时，请重试本轮。");
    if (error instanceof TypeError) throw new Error("网络连接中断，请重试。");
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

new Vue({
  el: "#decision",
  data: {
    owner: null,
    ready: false,
    busy: false,
    exhausted: false,
    error: "",
    turns: [],
    prompts: decisionPrompts,
    message: "",
    pending: null,
    stagedLocation: null,
    clearLocationOnSend: false,
    locating: false,
    locationRequest: 0,
    locationMessage: "",
    useMemory: false,
    lastErrorTraceId: "",
    accountBusy: false,
    accountNotice: "",
    accountError: "",
    savedSessions: [],
    sessionsCursor: null,
    memories: [],
    memoriesBefore: null,
    profileForm: editableProfile(),
  },
  computed: {
    result() { return this.turns.at(-1)?.reply ?? null; },
    hasSessionLocation() {
      const conditions = this.result?.explicit_conditions || this.result?.conditions;
      return conditions?.longitude != null && conditions.latitude != null;
    },
    locationStatus() {
      if (this.locationMessage) {
        return !this.locating && this.hasSessionLocation && !this.clearLocationOnSend
          ? `${this.locationMessage} 本对话仍使用之前的位置，可选择「不用位置」。`
          : this.locationMessage;
      }
      if (this.stagedLocation) return "已获取位置，将随下一条消息发送。";
      if (this.clearLocationOnSend) return "将在下一条消息中移除本对话的位置。";
      if (this.hasSessionLocation) return "本对话继续使用已提供的位置。";
      return "定位可选，用于按距离找店。";
    },
  },
  watch: {
    message(text) {
      if (!this.ready || this.pending) return;
      try {
        if (text || sessionStorage.getItem(decisionStorage)) this.save();
      } catch (_) { /* Posting still checks storage before sending. */ }
    },
  },
  mounted() { this.initialize(); },
  methods: {
    async initialize() {
      if (!sessionStorage.getItem("token")) {
        location.replace(`/login.html?next=${encodeURIComponent(decisionPage)}`);
        return;
      }
      this.error = "";
      try {
        const token = sessionStorage.getItem("token");
        const user = await decisionRequest("/api/user/me", {}, 8000);
        const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(token));
        this.owner = `${user.id}:${Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, "0")).join("")}`;
        let cached = null;
        try {
          cached = JSON.parse(sessionStorage.getItem(decisionStorage) || "null");
        } catch (error) {
          if (!(error instanceof SyntaxError)) throw error;
        }
        if (cached?.owner === this.owner) {
          let detail = null;
          let expired = false;
          if (cached.sessionId) {
            try {
              const path = `/api/agent/sessions/detail?session_id=${encodeURIComponent(cached.sessionId)}`;
              detail = await decisionRequest(path, {}, 8000);
            } catch (error) {
              if (error.status !== 404) throw error;
              expired = true;
              sessionStorage.removeItem(decisionStorage);
              this.error = "会话已过期，请开始新会话。";
            }
          }
          this.turns = detail ? restoredTurns(detail, cached.lastMessage) : [];
          this.pending = expired || !cached.pending?.createdAt || Date.now() - cached.pending.createdAt >= 3600000
            ? null : cached.pending;
          this.message = this.pending ? "" : (cached.draft || "");
          this.exhausted = !expired && (cached.exhausted === true || this.result?.turn_index >= detail?.turn_limit);
          if (this.pending) this.error = "上次提交的结果待确认，可以重试本轮。";
          if (this.exhausted) this.error = "会话轮次已达上限，请开始新会话。";
        } else {
          sessionStorage.removeItem(decisionStorage);
        }
        this.ready = true;
        if (this.turns.length) this.scrollToLatestReply();
      } catch (error) {
        this.error = error.message;
      }
    },
    save() {
      const latest = this.turns.at(-1);
      sessionStorage.setItem(decisionStorage, JSON.stringify({
        owner: this.owner, sessionId: this.result?.session_id, pending: this.pending, exhausted: this.exhausted,
        lastMessage: latest?.text ? { turnIndex: latest.index, text: latest.text } : undefined,
        draft: !this.pending && this.message ? this.message : undefined,
      }));
    },
    yuan(cents) { return `¥${(cents / 100).toFixed(2)}`; },
    dateTime(value) { return new Date(value).toLocaleString("zh-CN"); },
    orchestrationLabel(mode) {
      return {
        single_agent: "Single Agent（单智能体）",
        multi_agent: "Multi Agent（多智能体协同）",
      }[mode] || mode || "未知";
    },
    async accountAction(action) {
      if (this.accountBusy || this.busy) return;
      this.accountError = "";
      this.accountNotice = "";
      this.accountBusy = true;
      try {
        await action();
      } catch (error) {
        this.accountError = error.message;
      } finally {
        this.accountBusy = false;
      }
    },
    loadSessions(more = false) {
      return this.accountAction(async () => {
        const path = more
          ? `/api/agent/sessions?cursor=${encodeURIComponent(this.sessionsCursor)}`
          : "/api/agent/sessions";
        const page = await decisionRequest(path);
        if (more) {
          const seen = new Set(this.savedSessions.map((item) => item.session_id));
          this.savedSessions = [
            ...this.savedSessions,
            ...page.items.filter((item) => !seen.has(item.session_id)),
          ];
        } else {
          this.savedSessions = page.items;
        }
        this.sessionsCursor = page.next_cursor;
        if (!this.savedSessions.length) this.accountNotice = "没有可恢复的会话。";
      });
    },
    restoreSession(sessionId) {
      if (this.pending) return;
      return this.accountAction(async () => {
        const detail = await decisionRequest(`/api/agent/sessions/detail?session_id=${encodeURIComponent(sessionId)}`);
        const sameSession = this.result?.session_id === sessionId;
        const latest = this.turns.at(-1);
        this.turns = restoredTurns(detail, sameSession && latest ? { turnIndex: latest.index, text: latest.text } : null);
        if (!sameSession) this.message = "";
        this.resetLocation();
        this.lastErrorTraceId = "";
        this.exhausted = detail.result.turn_index >= detail.turn_limit;
        this.error = "";
        this.save();
        this.accountNotice = `已恢复第 ${detail.result.turn_index} 轮。`;
        window.bootstrap.Offcanvas.getInstance("#decision-sidebar")?.hide();
        this.scrollToLatestReply();
      });
    },
    removeSession(sessionId) {
      if (this.pending) return;
      return this.accountAction(async () => {
        await decisionRequest(`/api/agent/sessions/detail?session_id=${encodeURIComponent(sessionId)}`, {
          method: "DELETE",
        });
        this.savedSessions = this.savedSessions.filter((session) => session.session_id !== sessionId);
        if (this.result?.session_id === sessionId) {
          this.turns = [];
          this.message = "";
          this.pending = null;
          this.resetLocation();
          this.exhausted = false;
          this.error = "";
          this.lastErrorTraceId = "";
          sessionStorage.removeItem(decisionStorage);
        }
        this.accountNotice = "已删除这条会话。";
      });
    },
    loadMemories(more = false) {
      return this.accountAction(async () => {
        const page = await decisionRequest(more ? `/api/agent/memory?before=${this.memoriesBefore}` : "/api/agent/memory");
        this.memories = more ? [...this.memories, ...page.items] : page.items;
        this.memoriesBefore = page.next_before;
        const profile = page.items.find((item) => item.profile);
        if (!more) this.profileForm = editableProfile(profile?.profile);
        if (!this.memories.length) this.accountNotice = "还没有保存的记忆。";
      });
    },
    saveProfile() {
      return this.accountAction(async () => {
        const { category, budget, radius, dietary } = this.profileForm;
        const profile = { category: category || null, budget_per_person_fen: fen(budget),
          radius_m: radius === "" ? null : Number(radius), dietary_preferences: dietary || null };
        if (Object.values(profile).every((value) => value === null)) throw new Error("至少填写一项长期偏好。");
        const item = await decisionRequest("/api/agent/memory/profile", {
          method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(profile),
        });
        this.memories = [item, ...this.memories.filter((memory) => memory.id !== item.id)];
        this.profileForm = editableProfile(item.profile);
        this.accountNotice = "已保存长期偏好。";
      });
    },
    removeMemory(item) {
      return this.accountAction(async () => {
        await decisionRequest(`/api/agent/memory/${item.id}`, { method: "DELETE" });
        this.memories = this.memories.filter((memory) => memory.id !== item.id);
        if (item.profile) this.profileForm = editableProfile();
        this.accountNotice = "已删除这条记忆。";
      });
    },
    clearEpisodes() {
      return this.accountAction(async () => {
        const { deleted } = await decisionRequest("/api/agent/memory?kind=decision_turn", {
          method: "DELETE",
        });
        this.memories = this.memories.filter((memory) => Boolean(memory.profile));
        this.memoriesBefore = null;
        this.accountNotice = deleted ? "已清空保存的决策摘要。" : "没有可清空的决策摘要。";
      });
    },
    voucherStatus(status) {
      return {
        within_window: "本轮评估时在资料标注的有效期内 · 使用资格未核验",
        expired: "本轮评估时优惠资料已过期",
        upcoming: "本轮评估时优惠资料尚未生效",
        unlisted: "本轮评估时优惠资料已下架",
        unknown: "本轮评估时有效期未知 · 尚未确认可用",
      }[status];
    },
    allCandidatesOverBudget(decision) {
      return Boolean(decision.candidates?.length) &&
        decision.candidates.every((shop) => shop.budget_match?.status === "over_budget");
    },
    citations(decision, shop) {
      const page = decision.evidence.find((item) => item.shop_id === shop.shop_id);
      return (page?.items || []).filter((note) => shop.citations.includes(`blog:${note.source_id}`));
    },
    knowledgeCitations(decision, shop) {
      const knowledge = decision.evidence.find((item) => item.shop_id === shop.shop_id)?.knowledge;
      return (knowledge?.citations || []).filter((item) => shop.citations.includes(item.reference));
    },
    vouchers(decision, shop) {
      const page = decision.vouchers.find((item) => item.shop_id === shop.shop_id);
      return (page?.items || []).filter((voucher) => shop.voucher_ids.includes(voucher.voucher_id));
    },
    scrollToLatestReply() {
      this.$nextTick(() => this.$refs.replies?.at(-1)?.scrollIntoView({ block: "nearest" }));
    },
    startNew() {
      if (this.busy || this.accountBusy) return;
      this.turns = [];
      this.message = "";
      this.pending = null;
      this.resetLocation();
      this.exhausted = false;
      this.error = "";
      this.lastErrorTraceId = "";
      sessionStorage.removeItem(decisionStorage);
      this.$nextTick(() => this.$refs.composer?.focus());
    },
    resetLocation() {
      this.locationRequest += 1;
      this.stagedLocation = null;
      this.clearLocationOnSend = false;
      this.locating = false;
      this.locationMessage = "";
    },
    useCurrentLocation() {
      if (!navigator.geolocation) {
        this.locationMessage = "浏览器不支持定位。";
        return;
      }
      const request = ++this.locationRequest;
      this.locationMessage = "正在获取位置…";
      this.locating = true;
      navigator.geolocation.getCurrentPosition(({ coords }) => {
        if (request !== this.locationRequest) return;
        this.locating = false;
        if (!Number.isFinite(coords.longitude) || Math.abs(coords.longitude) > 180 ||
            !Number.isFinite(coords.latitude) || Math.abs(coords.latitude) > 85.05112878) {
          this.locationMessage = "当前位置超出距离检索范围。";
          return;
        }
        this.stagedLocation = [coords.longitude, coords.latitude];
        this.clearLocationOnSend = false;
        this.locationMessage = "";
      }, ({ code }) => {
        if (request !== this.locationRequest) return;
        this.locating = false;
        this.locationMessage = code === 1
          ? "未授权定位。"
          : "暂时无法定位。";
      }, { timeout: 10000, maximumAge: 0, enableHighAccuracy: false });
    },
    dropLocation() {
      this.resetLocation();
      this.clearLocationOnSend = this.hasSessionLocation;
    },
    choosePrompt(text) {
      this.message = text;
      this.$refs.composer?.focus();
    },
    sendOnEnter(event) {
      if (event.isComposing || event.keyCode === 229 || event.shiftKey || event.altKey || event.ctrlKey || event.metaKey) return;
      event.preventDefault();
      this.submit();
    },
    submit() {
      if (this.busy || this.accountBusy || this.pending || this.exhausted || this.locating) return;
      const text = this.message.trim();
      if (!text) return;
      this.error = "";
      this.lastErrorTraceId = "";
      try {
        const body = { text };
        if (this.useMemory) body.memory_enabled = true;
        if (this.result) body.session_id = this.result.session_id;
        if (this.stagedLocation) body.location = this.stagedLocation;
        if (this.clearLocationOnSend) body.clear_fields = ["location"];
        this.pending = { key: crypto.randomUUID(), body, createdAt: Date.now() };
        try {
          this.save();
        } catch (error) {
          this.pending = null;
          throw new Error("浏览器无法保存本轮请求，请检查会话存储后重试。");
        }
        this.message = "";
        this.resetLocation();
        this.send();
      } catch (error) {
        this.error = error.message;
      }
    },
    async send() {
      if (this.busy || this.accountBusy || !this.pending) return;
      this.error = "";
      this.busy = true;
      try {
        const { key, body } = this.pending;
        const result = await decisionRequest("/api/agent/turn", {
          method: "POST",
          headers: { "Content-Type": "application/json", "Idempotency-Key": key },
          body: JSON.stringify(body),
        });
        if (result?.decision?.status === "failed" && result.decision.errors?.some((item) => item.code === "auth_error")) {
          this.pending = null;
          this.save();
          sessionStorage.removeItem("token");
          location.replace(`/login.html?next=${encodeURIComponent(decisionPage)}`);
          return;
        }
        const turn = { index: result.turn_index, reply: result, text: body.text || "" };
        if (this.result?.session_id !== result.session_id || this.result.turn_index < result.turn_index) {
          this.turns.push(turn);
        } else if (this.result.turn_index === result.turn_index) {
          this.turns.splice(-1, 1, turn);
        }
        this.pending = null;
        this.lastErrorTraceId = "";
        this.save();
        this.scrollToLatestReply();
      } catch (error) {
        if (error.budgetTimeout || error.status === 422 ||
            ["max_turns_exceeded", "model_unavailable", "intent_error", "idempotency_conflict", "idempotency_expired"].includes(error.code)) {
          const recoverable = this.pending?.body;
          this.message = recoverable?.text || "";
          this.stagedLocation = recoverable?.location || null;
          this.clearLocationOnSend = recoverable?.clear_fields?.includes("location") || false;
          this.pending = null;
          this.exhausted = error.code === "max_turns_exceeded";
          this.save();
        }
        this.lastErrorTraceId = error.traceId || "";
        this.error = error.message;
      } finally {
        this.busy = false;
      }
    },
  },
});
