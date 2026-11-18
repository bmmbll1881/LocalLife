Life.mount({
  data() {
    return {
      title: "",
      content: "",
      photos: [],
      selected: {},
      keyword: "",
      shops: [],
      searched: false,
      searching: false,
      shopError: "",
      shopCurrent: 1,
      shopFinished: false,
      lastKeyword: "",
      busy: false,
      uploading: false,
      submitted: false,
    };
  },
  created() {
    this.load();
  },
  mounted() {
    this.leaveGuard = (event) => {
      if (
        !this.submitted &&
        (this.title || this.content || this.photos.length)
      ) {
        event.preventDefault();
        event.returnValue = "";
      }
    };
    window.addEventListener("beforeunload", this.leaveGuard);
  },
  beforeDestroy() {
    window.removeEventListener("beforeunload", this.leaveGuard);
  },
  methods: {
    async load() {
      this.loading = true;
      this.error = "";
      try {
        this.user = await Life.user();
        const id = new URLSearchParams(location.search).get("shopId");
        if (id) {
          if (!/^[1-9]d*$/.test(id)) throw new Error("店铺链接无效。");
          this.selected = (await axios.get("/shop/" + id)).data || {};
        }
      } catch (e) {
        this.fail(e);
      } finally {
        this.loading = false;
      }
    },
    async searchShops(reset) {
      if (this.searching) return;
      this.searching = true;
      this.shopError = "";
      this.searched = true;
      const next = reset ? 1 : this.shopCurrent + 1;
      if (reset) {
        this.shops = [];
        this.lastKeyword = this.keyword;
        this.shopFinished = false;
      }
      try {
        const rows =
          (
            await axios.get("/shop/of/name", {
              params: { name: this.lastKeyword, current: next },
            })
          ).data || [];
        this.shops = reset ? rows : this.shops.concat(rows);
        this.shopCurrent = next;
        this.shopFinished = rows.length < 10;
      } catch (e) {
        this.shopError = Life.error(e);
      } finally {
        this.searching = false;
      }
    },
    async upload(event) {
      const input = event.target,
        files = Array.from(input.files || []);
      if (!files.length) return;
      if (files.length + this.photos.length > 9) {
        this.error = "一篇笔记最多 9 张照片。";
        input.value = "";
        return;
      }
      if (
        files.some(
          (file) =>
            file.size > 10 * 1024 * 1024 ||
            !/.(jpe?g|png|gif|webp)$/i.test(file.name),
        )
      ) {
        this.error = "请选择 10MB 以内的 JPG、PNG、GIF 或 WebP 图片。";
        input.value = "";
        return;
      }
      this.uploading = true;
      this.error = "";
      try {
        for (const file of files) {
          const data = new FormData();
          data.append("file", file);
          const path = (await axios.post("/upload/blog", data)).data;
          this.photos.push("/imgs" + path);
        }
      } catch (e) {
        this.fail(e);
      } finally {
        this.uploading = false;
        input.value = "";
      }
    },
    async removePhoto(index) {
      if (this.uploading || this.busy) return;
      this.uploading = true;
      this.error = "";
      try {
        await axios.get("/upload/blog/delete", {
          params: { name: this.photos[index] },
        });
        this.photos.splice(index, 1);
      } catch (e) {
        this.fail(e);
      } finally {
        this.uploading = false;
      }
    },
    async publish() {
      if (this.busy || this.uploading) return;
      this.error = "";
      if (
        !this.title.trim() ||
        !this.content.trim() ||
        !this.selected.id ||
        !this.photos.length
      ) {
        this.error = "请填写标题、正文，上传至少一张照片并选择关联店铺。";
        return;
      }
      this.busy = true;
      try {
        const result = await axios.post("/blog", {
          title: this.title.trim(),
          content: this.content.trim(),
          images: this.photos.join(","),
          shopId: this.selected.id,
        });
        this.submitted = true;
        location.href = result.data
          ? "/blog-detail.html?id=" + result.data
          : "/info.html";
      } catch (e) {
        this.fail(e);
      } finally {
        this.busy = false;
      }
    },
  },
});
