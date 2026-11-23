const decisionStorage = "locallife.decision";
const decisionPage = "/decision.html";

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

function editable(result) {
  const conditions = result?.explicit_conditions || result?.conditions || {};
  return {
    preference: conditions.preference_text ?? "",
    people: conditions.people ?? "",
    budget: conditions.budget_per_person_fen == null ? "" : (conditions.budget_per_person_fen / 100).toFixed(2),
    longitude: conditions.longitude ?? "",
    latitude: conditions.latitude ?? "",
    radius: conditions.radius_m ?? "",
    bill: result?.bill_amount_fen == null ? "" : (result.bill_amount_fen / 100).toFixed(2),
    confirmed: result?.conditions_confirmed ?? false,
  };
}

function editableProfile(profile = {}) {
  return {
    category: profile.category ?? "",
    budget: profile.budget_per_person_fen == null ? "" : (profile.budget_per_person_fen / 100).toFixed(2),
    radius: profile.radius_m ?? "",
    dietary: profile.dietary_preferences ?? "",
  };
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
      const retryable = (response.status === 409 && code !== "max_turns_exceeded") || response.status === 504;
      const error = new Error(code === "max_turns_exceeded" ? `${message} 请开始新会话。` : retryable
        ? `${message} 可以重试本轮。` : message);
      error.status = response.status;
      error.code = code;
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
    result: null,
    pending: null,
    useModelPlanner: false,
    useMemory: false,
    accountBusy: false,
    accountNotice: "",
    accountError: "",
    savedSessions: [],
    sessionsOffset: null,
    memories: [],
    memoriesBefore: null,
    profileForm: editableProfile(),
    form: editable(null),
  },
  computed: {
    decision() { return this.result?.decision; },
    limitations() { return [...new Set(this.decision.limitations)]; },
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
          let restored = null;
          let expired = false;
          if (cached.sessionId) {
            try {
              const path = `/api/agent/sessions/detail?session_id=${encodeURIComponent(cached.sessionId)}`;
              restored = (await decisionRequest(path, {}, 8000)).result;
            } catch (error) {
              if (error.status !== 404) throw error;
              expired = true;
              sessionStorage.removeItem(decisionStorage);
              this.error = "会话已过期，请开始新会话。";
            }
          }
          this.result = restored;
          this.pending = expired || !cached.pending?.createdAt || Date.now() - cached.pending.createdAt >= 3600000
            ? null : cached.pending;
          this.exhausted = !expired && cached.exhausted === true;
          this.form = { ...editable(this.result), ...this.pending?.form };
          if (this.pending) this.error = "上次提交的结果待确认，可以重试本轮。";
          if (this.exhausted) this.error = "会话轮次已达上限，请开始新会话。";
        } else {
          sessionStorage.removeItem(decisionStorage);
        }
        this.ready = true;
      } catch (error) {
        this.error = error.message;
      }
    },
    save() {
      sessionStorage.setItem(decisionStorage, JSON.stringify({
        owner: this.owner, sessionId: this.result?.session_id, pending: this.pending, exhausted: this.exhausted,
      }));
    },
    yuan(cents) { return `¥${(cents / 100).toFixed(2)}`; },
    dateTime(value) { return new Date(value).toLocaleString("zh-CN"); },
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
        const offset = more ? this.sessionsOffset : 0;
        const page = await decisionRequest(`/api/agent/sessions?offset=${offset}`);
        this.savedSessions = more ? [...this.savedSessions, ...page.items] : page.items;
        this.sessionsOffset = page.next_offset;
        if (!this.savedSessions.length) this.accountNotice = "没有可恢复的会话。";
      });
    },
    restoreSession(sessionId) {
      if (this.pending) return;
      return this.accountAction(async () => {
        const { result, conditions, turn_limit: turnLimit } = await decisionRequest(`/api/agent/sessions/detail?session_id=${encodeURIComponent(sessionId)}`);
        this.result = result;
        this.form = editable({ ...result, explicit_conditions: conditions });
        this.exhausted = result.turn_index >= turnLimit;
        this.error = "";
        this.save();
        this.accountNotice = `已恢复第 ${result.turn_index} 轮。`;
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
    voucherStatus(status) {
      return {
        within_window: "本轮评估时在资料标注的有效期内 · 使用资格未核验",
        expired: "本轮评估时优惠资料已过期",
        upcoming: "本轮评估时优惠资料尚未生效",
        unlisted: "本轮评估时优惠资料已下架",
        unknown: "本轮评估时有效期未知",
      }[status];
    },
    citations(shop) {
      const page = this.decision.evidence.find((item) => item.shop_id === shop.shop_id);
      return (page?.items || []).filter((note) => shop.citations.includes(`blog:${note.source_id}`));
    },
    knowledgeCitations(shop) {
      const knowledge = this.decision.evidence.find((item) => item.shop_id === shop.shop_id)?.knowledge;
      return (knowledge?.citations || []).filter((item) => shop.citations.includes(item.reference));
    },
    vouchers(shop) {
      const page = this.decision.vouchers.find((item) => item.shop_id === shop.shop_id);
      return (page?.items || []).filter((voucher) => shop.voucher_ids.includes(voucher.voucher_id));
    },
    startNew() {
      if (this.busy) return;
      this.result = null;
      this.pending = null;
      this.exhausted = false;
      this.error = "";
      this.form = editable(null);
      sessionStorage.removeItem(decisionStorage);
    },
    submit() {
      if (this.busy || this.accountBusy || this.pending || this.exhausted) return;
      this.error = "";
      try {
        const { preference, people, budget, longitude, latitude, radius, bill, confirmed } = this.form;
        if ((longitude === "") !== (latitude === "")) throw new Error("请一起填写经度和纬度。");
        const conditions = Object.fromEntries(Object.entries({
          preference_text: preference || null,
          people: people === "" ? null : Number(people),
          budget_per_person_fen: fen(budget),
          longitude: longitude === "" ? null : Number(longitude),
          latitude: latitude === "" ? null : Number(latitude),
          radius_m: radius === "" ? null : Number(radius),
        }).filter(([, value]) => value !== null));
        const body = {
          conditions, conditions_confirmed: confirmed,
          orchestration: this.useModelPlanner ? "model_planner" : "supervisor",
        };
        if (this.useMemory) body.memory_enabled = true;
        if (this.result) body.session_id = this.result.session_id;
        if (bill !== "") body.bill_amount_fen = fen(bill);
        const pending = { key: crypto.randomUUID(), body, form: { ...this.form }, createdAt: Date.now() };
        this.pending = pending;
        try {
          this.save();
        } catch (error) {
          this.pending = null;
          throw new Error("浏览器无法保存本轮请求，请检查会话存储后重试。");
        }
        this.send();
      } catch (error) {
        this.error = error.message;
      }
    },
    async send() {
      if (this.busy || !this.pending) return;
      this.error = "";
      this.busy = true;
      try {
        const { key, body } = this.pending;
        this.result = await decisionRequest("/api/agent/turn", {
          method: "POST",
          headers: { "Content-Type": "application/json", "Idempotency-Key": key },
          body: JSON.stringify(body),
        });
        this.pending = null;
        this.form = editable(this.result);
        this.save();
      } catch (error) {
        if (error.status === 422 || ["max_turns_exceeded", "model_unavailable"].includes(error.code)) {
          this.pending = null;
          this.exhausted = error.code === "max_turns_exceeded";
          this.save();
        }
        this.error = error.message;
      } finally {
        this.busy = false;
      }
    },
  },
});
