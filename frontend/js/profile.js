Life.mount({
  data() {
    return {
      util,
      info: {},
      tab: "mine",
      posts: [],
      current: 1,
      cursor: Date.now() + 1,
      offset: 0,
      finished: false,
      listLoading: false,
      listRequest: 0,
      signCount: null,
      signed: false,
      signing: false,
      loggingOut: false,
    };
  },
  created() {
    this.load();
  },
  methods: {
    async load() {
      if (this.loading) return;
      this.loading = true;
      this.error = "";
      try {
        this.user = await Life.user();
        const replies = await Promise.all([
          axios.get("/user/info/" + this.user.id),
          axios.get("/user/signCount"),
        ]);
        this.info = replies[0].data || {};
        this.signCount = replies[1].data;
        await this.loadPosts(true);
      } catch (e) {
        this.fail(e);
      } finally {
        this.loading = false;
      }
    },
    switchTab(tab) {
      if (this.tab === tab) return;
      this.tab = tab;
      this.loadPosts(true);
    },
    async loadPosts(reset) {
      if (!reset && this.listLoading) return;
      const request = ++this.listRequest,
        tab = this.tab;
      this.listLoading = true;
      this.error = "";
      if (reset) {
        this.posts = [];
        this.current = 1;
        this.cursor = Date.now() + 1;
        this.offset = 0;
        this.finished = false;
      }
      const next = reset ? 1 : this.current + 1;
      try {
        const response =
          tab === "mine"
            ? await axios.get("/blog/of/me", { params: { current: next } })
            : await axios.get("/blog/of/follow", {
                params: { lastId: this.cursor, offset: this.offset },
              });
        if (request !== this.listRequest) return;
        const data = response.data;
        const rows = tab === "mine" ? data || [] : (data || {}).list || [];
        this.posts = reset
          ? rows
          : this.posts.concat(
              rows.filter((b) => !this.posts.some((old) => old.id === b.id)),
            );
        this.current = next;
        this.finished = rows.length < (tab === "mine" ? 10 : 2);
        if (tab === "feed" && data) {
          this.cursor = data.minTime;
          this.offset = data.offset;
        }
      } catch (e) {
        if (request === this.listRequest) this.fail(e);
      } finally {
        if (request === this.listRequest) this.listLoading = false;
      }
    },
    async sign() {
      if (this.signing) return;
      this.signing = true;
      this.error = "";
      try {
        await axios.post("/user/sign");
        this.signCount = (await axios.get("/user/signCount")).data;
        this.signed = true;
        this.notice = "今日签到已记录。";
      } catch (e) {
        this.fail(e);
      } finally {
        this.signing = false;
      }
    },
    async logout() {
      if (this.loggingOut) return;
      this.loggingOut = true;
      this.error = "";
      try {
        await axios.post("/user/logout");
        sessionStorage.removeItem("token");
        sessionStorage.removeItem("userInfo");
        location.href = "/index.html";
      } catch (e) {
        this.fail(e);
      } finally {
        this.loggingOut = false;
      }
    },
  },
});
