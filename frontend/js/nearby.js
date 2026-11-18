Life.mount({
  data() {
    return {
      util,
      types: [],
      typeId: "",
      radius: 3000,
      longitude: "",
      latitude: "",
      locationNote: "",
      locating: false,
      shops: [],
      current: 1,
      finished: false,
      searched: "",
      criteria: null,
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
        this.types = (await axios.get("/shop-type/list")).data || [];
        if (!this.typeId && this.types.length) this.typeId = this.types[0].id;
      } catch (e) {
        this.fail(e);
      } finally {
        this.loading = false;
      }
    },
    locate() {
      if (!navigator.geolocation) {
        this.error = "浏览器不支持定位，请手动填写坐标。";
        return;
      }
      this.locating = true;
      this.error = "";
      navigator.geolocation.getCurrentPosition(
        (p) => {
          this.longitude = p.coords.longitude;
          this.latitude = p.coords.latitude;
          this.locationNote = "已取得浏览器位置，可点击查找。";
          this.locating = false;
        },
        () => {
          this.error = "未能取得位置。请允许定位，或手动填写坐标后重试。";
          this.locating = false;
        },
        { timeout: 10000, maximumAge: 60000 },
      );
    },
    search() {
      if (this.loading) return;
      const x = Number(this.longitude),
        y = Number(this.latitude);
      if (
        this.longitude === "" ||
        this.latitude === "" ||
        !Number.isFinite(x) ||
        !Number.isFinite(y) ||
        x < -180 ||
        x > 180 ||
        y < -85.05112878 ||
        y > 85.05112878 ||
        !this.typeId
      ) {
        this.error = "请选择分类并提供有效的经纬度。";
        return;
      }
      this.locationNote = "已提供经纬度，结果基于本次确认的位置。";
      this.criteria = { typeId: this.typeId, x, y, radius: this.radius };
      this.searched =
        (this.types.find((t) => t.id === Number(this.typeId)) || {}).name +
        " · " +
        this.radius / 1000 +
        " 公里";
      this.query(true);
    },
    async query(reset) {
      if (this.loading || !this.criteria) return;
      this.loading = true;
      this.error = "";
      const next = reset ? 1 : this.current + 1;
      if (reset) {
        this.shops = [];
        this.finished = false;
      }
      try {
        const rows =
          (
            await axios.get("/shop/of/type", {
              params: Object.assign({}, this.criteria, { current: next }),
            })
          ).data || [];
        if (
          rows.some(
            (s) =>
              typeof s.distance !== "number" || !Number.isFinite(s.distance),
          )
        )
          throw new Error("返回的店铺缺少有效距离，请重新查找。");
        this.shops = reset ? rows : this.shops.concat(rows);
        this.current = next;
        this.finished = rows.length < 5;
      } catch (e) {
        this.fail(e);
      } finally {
        this.loading = false;
      }
    },
  },
});
