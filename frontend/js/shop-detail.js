Life.mount({
  data() {
    return {
      shop: {},
      typeName: "",
      vouchers: [],
      evidence: [],
      voucherError: "",
      evidenceError: "",
      evidenceCurrent: 1,
      evidenceLoading: false,
      evidenceFinished: false,
      bill: "",
      people: 1,
      voucherId: "",
      conditions: false,
      estimate: null,
      calculating: false,
    };
  },
  computed: {
    covers() {
      const images = util.splitImages(this.shop.images);
      return images.length ? images : [""];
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
      this.voucherError = "";
      this.evidenceError = "";
      try {
        const id = Life.id();
        this.shop = (await axios.get("/shop/" + id)).data || {};
        if (!this.shop.id) throw new Error("店铺不存在。");
        await Promise.all([
          this.loadVouchers(),
          this.loadEvidence(true),
          this.loadType(),
        ]);
      } catch (e) {
        this.fail(e);
      } finally {
        this.loading = false;
      }
    },
    async loadType() {
      try {
        const types = (await axios.get("/shop-type/list")).data || [];
        this.typeName =
          (types.find((t) => t.id === this.shop.typeId) || {}).name || "";
      } catch (e) {
        this.fail(e);
      }
    },
    async loadVouchers() {
      try {
        this.vouchers =
          (await axios.get("/voucher/list/" + this.shop.id)).data || [];
      } catch (e) {
        this.voucherError = Life.error(e);
      }
    },
    async loadEvidence(reset) {
      if (this.evidenceLoading) return;
      this.evidenceLoading = true;
      this.evidenceError = "";
      const page = reset ? 1 : this.evidenceCurrent + 1;
      try {
        const data = (
          await axios.get("/shop/" + this.shop.id + "/evidence", {
            params: { current: page },
          })
        ).data;
        this.evidence = reset ? data.items : this.evidence.concat(data.items);
        this.evidenceCurrent = page;
        this.evidenceFinished = data.items.length < 10;
      } catch (e) {
        this.evidenceError = Life.error(e);
      } finally {
        this.evidenceLoading = false;
      }
    },
    validity(value) {
      return (
        {
          expired: "资料已过期",
          upcoming: "尚未进入资料有效期",
          within_window: "处于记载有效期内，使用资格仍未核验",
          unknown: "有效期不完整，无法确认当前有效",
        }[value] || "适用情况待核验"
      );
    },
    async calculate() {
      if (this.calculating) return;
      this.error = "";
      this.estimate = null;
      if (!/^(0|[1-9]\d*)(\.\d{1,2})?$/.test(this.bill)) {
        this.error = "请填写非负金额，最多两位小数。";
        return;
      }
      const parts = this.bill.split("."),
        fen = Number(parts[0]) * 100 + Number((parts[1] || "").padEnd(2, "0"));
      if (
        !Number.isSafeInteger(fen) ||
        fen > 1000000000 ||
        !Number.isInteger(this.people) ||
        this.people < 1 ||
        this.people > 1000
      ) {
        this.error = "金额或分摊人数超出允许范围。";
        return;
      }
      this.calculating = true;
      try {
        this.estimate = (
          await axios.post("/voucher/estimate", {
            billAmount: fen,
            people: this.people,
            voucherId: this.voucherId || null,
            conditionsConfirmed: Boolean(this.voucherId) && this.conditions,
          })
        ).data;
      } catch (e) {
        this.fail(e);
      } finally {
        this.calculating = false;
      }
    },
  },
});
