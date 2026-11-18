Life.mount({
  data() {
    return { tab: "all", messages: [] };
  },
  computed: {
    visible() {
      return this.messages.filter(
        (m) => this.tab === "all" || m.kind === this.tab,
      );
    },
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
        const data = (await axios.get("/user/notifications")).data || {};
        this.messages = (data.likes || [])
          .map((m) =>
            Object.assign({}, m, {
              kind: "like",
              key: "like-" + m.blogId + "-" + m.userId,
              time: m.likedAt,
            }),
          )
          .concat(
            (data.followers || []).map((m) =>
              Object.assign({}, m, {
                kind: "follow",
                key: "follow-" + m.userId,
                time: m.followedAt,
              }),
            ),
          )
          .sort(
            (a, b) => (Date.parse(b.time) || 0) - (Date.parse(a.time) || 0),
          );
      } catch (e) {
        this.fail(e);
      } finally {
        this.loading = false;
      }
    },
  },
});
