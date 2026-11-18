Life.mount({
  data() {
    return {
      util,
      blog: {},
      shop: {},
      likes: [],
      followed: false,
      followReady: false,
      following: false,
      liking: false,
      shopError: "",
      likesError: "",
    };
  },
  computed: {
    covers() {
      const rows = util.splitImages(this.blog.images);
      return rows.length ? rows : [""];
    },
    content() {
      return Life.text(this.blog.content);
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
      this.followReady = false;
      try {
        const id = Life.id();
        this.user = await Life.user();
        await this.loadBlog(id);
        await Promise.all([this.loadShop(), this.loadLikes()]);
        if (this.user.id !== this.blog.userId) {
          this.followed = (
            await axios.get("/follow/or/not/" + this.blog.userId)
          ).data;
          this.followReady = true;
        }
      } catch (e) {
        this.fail(e);
      } finally {
        this.loading = false;
      }
    },
    async loadBlog(id) {
      this.blog = (await axios.get("/blog/" + id)).data || {};
      if (!this.blog.id) throw new Error("笔记不存在。");
    },
    async loadShop() {
      this.shopError = "";
      try {
        this.shop = (await axios.get("/shop/" + this.blog.shopId)).data || {};
      } catch (e) {
        this.shopError = "关联店铺资料暂时无法加载。";
      }
    },
    async loadLikes() {
      this.likesError = "";
      try {
        this.likes =
          (await axios.get("/blog/likes/" + this.blog.id)).data || [];
      } catch (e) {
        this.likesError = Life.error(e);
      }
    },
    async like() {
      if (this.liking) return;
      this.liking = true;
      this.error = "";
      try {
        await axios.put("/blog/like/" + this.blog.id);
        await this.loadBlog(this.blog.id);
        await this.loadLikes();
      } catch (e) {
        this.fail(e);
      } finally {
        this.liking = false;
      }
    },
    async follow() {
      if (this.following || !this.followReady) return;
      this.following = true;
      this.error = "";
      try {
        await axios.put("/follow/" + this.blog.userId + "/" + !this.followed);
        this.followed = !this.followed;
      } catch (e) {
        this.fail(e);
      } finally {
        this.following = false;
      }
    },
  },
});
