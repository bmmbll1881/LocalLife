/* 基础页面共用行为。用户资料和笔记始终以文本渲染。 */
window.Life = {
  image(value, avatar) {
    return value
      ? util.resolveImage(value)
      : avatar
        ? "/imgs/icons/default-icon.png"
        : "/imgs/placeholder.svg";
  },
  imageError(event) {
    const image = event.target;
    if (image.dataset.fallback) return;
    image.dataset.fallback = "true";
    image.src = "/imgs/placeholder.svg";
  },
  error(value) {
    return typeof value === "string"
      ? value
      : (value && value.message) || "请求未成功，请重试。";
  },
  id() {
    const raw = new URLSearchParams(location.search).get("id") || "";
    const value = Number(raw);
    if (!/^\d+$/.test(raw) || !Number.isSafeInteger(value) || value < 1)
      throw new Error("链接中的编号无效，请从列表重新进入。");
    return value;
  },
  async user() {
    if (!sessionStorage.getItem("token")) {
      location.replace(
        "/login.html?next=" +
          encodeURIComponent(location.pathname + location.search),
      );
      throw new Error("请先登录。");
    }
    return (await axios.get("/user/me")).data;
  },
  text(html) {
    const doc = new DOMParser().parseFromString(
      String(html || ""),
      "text/html",
    );
    doc
      .querySelectorAll("script,style,iframe,object")
      .forEach((node) => node.remove());
    doc.querySelectorAll("br").forEach((node) => node.replaceWith("\n"));
    doc.querySelectorAll("p,div,li").forEach((node) => node.append("\n"));
    return (doc.body.textContent || "").trim();
  },
  date(value) {
    if (!value) return "时间未记录";
    const date = new Date(value);
    return Number.isNaN(date.getTime())
      ? "时间未记录"
      : date.toLocaleString("zh-CN", { hour12: false });
  },
  mount(options) {
    return new Vue(
      Object.assign({ el: "#app" }, options, {
        mixins: [
          {
            data() {
              return { loading: false, error: "", notice: "", user: {} };
            },
            methods: {
              image: Life.image,
              onImageError: Life.imageError,
              date: Life.date,
              money: util.formatFen,
              back() {
                if (
                  history.length > 1 &&
                  document.referrer &&
                  new URL(document.referrer).origin === location.origin
                )
                  history.back();
                else location.href = "/index.html";
              },
              fail(error) {
                this.error = Life.error(error);
              },
            },
          },
        ],
      }),
    );
  },
};
