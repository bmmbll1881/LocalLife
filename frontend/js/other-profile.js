Life.mount({
  data() {
    return {
      util,
      profile: {},
      info: {},
      posts: [],
      common: [],
      followed: false,
      following: false,
      current: 1,
      finished: false,
      postLoading: false,
    };
  },
  created() {
    this.load();
  },
  methods: {
    async load() {
      this.loading = true;
      this.error = "";
      try {
        const id = Life.id();
        this.user = await Life.user();
        this.profile = (await axios.get("/user/" + id)).data || {};
        if (!this.profile.id) throw new Error("该用户不存在。");
        this.info = (await axios.get("/user/info/" + id)).data || {};
        if (this.profile.id !== this.user.id) {
          const results = await Promise.all([
            axios.get("/follow/or/not/" + id),
            axios.get("/follow/common/" + id),
          ]);
          this.followed = results[0].data;
          this.common = results[1].data || [];
        }
        await this.loadPosts(true);
      } catch (e) {
        this.fail(e);
      } finally {
        this.loading = false;
      }
    },
    async loadPosts(reset) {
      if (this.postLoading) return;
      this.postLoading = true;
      const page = reset ? 1 : this.current + 1;
      try {
        const rows =
          (
            await axios.get("/blog/of/user", {
              params: { id: this.profile.id, current: page },
            })
          ).data || [];
        this.posts = reset ? rows : this.posts.concat(rows);
        this.current = page;
        this.finished = rows.length < 10;
      } catch (e) {
        this.fail(e);
      } finally {
        this.postLoading = false;
      }
    },
    async follow() {
      if (this.following) return;
      this.following = true;
      this.error = "";
      try {
        await axios.put("/follow/" + this.profile.id + "/" + !this.followed);
        this.followed = !this.followed;
        this.notice = this.followed ? "已关注。" : "已取消关注。";
      } catch (e) {
        this.fail(e);
      } finally {
        this.following = false;
      }
    },
  },
});
