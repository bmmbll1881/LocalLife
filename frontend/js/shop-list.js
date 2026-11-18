Life.mount({
  data() {
    return {
      util,
      types: [],
      typeId: "",
      keyword: "",
      sortBy: "",
      shops: [],
      current: 0,
      finished: false,
      criteria: null,
    };
  },
  computed: {
    typeName() {
      return (
        (this.types.find((t) => t.id === Number(this.typeId)) || {}).name || ""
      );
    },
  },
  created() {
    const params = new URLSearchParams(location.search);
    this.typeId = Number(params.get("type")) || "";
    this.keyword = this.typeId ? "" : params.get("name") || "";
    this.load();
  },
  methods: {
    async load() {
      try {
        this.types = (await axios.get("/shop-type/list")).data || [];
        await this.query(true);
      } catch (e) {
        this.fail(e);
      }
    },
    search() {
      if (this.loading) return;
      if (this.keyword) {
        this.typeId = "";
        this.sortBy = "";
      }
      this.query(true);
    },
    selectType() {
      this.keyword = "";
      this.sortBy = "";
      this.query(true);
    },
    sort(value) {
      if (this.loading) return;
      this.sortBy = value;
      this.query(true);
    },
    async query(reset) {
      if (this.loading) return;
      if (reset) {
        this.criteria = {
          typeId: this.typeId,
          keyword: this.keyword,
          sortBy: this.sortBy,
        };
        this.shops = [];
        this.current = 0;
        this.finished = false;
      }
      if (!this.criteria) return;
      this.loading = true;
      this.error = "";
      const next = this.current + 1,
        c = this.criteria,
        byType = Boolean(c.typeId);
      try {
        const params = byType
          ? { typeId: c.typeId, current: next, sortBy: c.sortBy }
          : { name: c.keyword, current: next };
        const rows =
          (
            await axios.get(byType ? "/shop/of/type" : "/shop/of/name", {
              params,
            })
          ).data || [];
        this.shops = this.shops.concat(rows);
        this.current = next;
        this.finished = rows.length < (byType ? 5 : 10);
      } catch (e) {
        this.fail(e);
      } finally {
        this.loading = false;
      }
    },
  },
});
