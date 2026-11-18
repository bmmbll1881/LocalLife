let commonURL = "/api";

// 设置后台服务地址
axios.defaults.baseURL = commonURL;
axios.defaults.timeout = 8000;

// 请求拦截器：把当前会话的 token 放进请求头。
// 后端同时接受裸 token 与 "Bearer <token>" 两种写法。
axios.interceptors.request.use(
  (config) => {
    const token = sessionStorage.getItem("token");
    if (token) config.headers["authorization"] = `Bearer ${token}`;
    return config;
  },
  (error) => Promise.reject(error)
);

axios.interceptors.response.use(
  (response) => {
    // 业务层失败：保留后端给出的可读原因。
    if (response.data && response.data.success === false) {
      return Promise.reject(response.data.errorMsg || "请求未成功");
    }
    return response.data;
  },
  (error) => {
    if (error.response && error.response.status === 401) {
      // 会话失效：清理并回到登录页，保留来源地址。
      sessionStorage.removeItem("token");
      const next = encodeURIComponent(location.pathname + location.search);
      setTimeout(() => {
        location.href = "/login.html?next=" + next;
      }, 200);
      return Promise.reject("登录状态已失效，请重新登录");
    }
    const message =
      (error.response && error.response.data && error.response.data.errorMsg) ||
      (error.code === "ECONNABORTED" ? "请求超时，请重试" : "网络异常，请稍后再试");
    return Promise.reject(message);
  }
);

axios.defaults.paramsSerializer = function (params) {
  let p = "";
  Object.keys(params).forEach((k) => {
    if (params[k] !== undefined && params[k] !== null && params[k] !== "") {
      p = p + "&" + encodeURIComponent(k) + "=" + encodeURIComponent(params[k]);
    }
  });
  return p;
};

const util = {
  commonURL,
  getUrlParam(name) {
    return new URLSearchParams(window.location.search).get(name) || "";
  },
  formatPrice(val) {
    if (typeof val === "number") return Number.isFinite(val) ? (val / 100).toFixed(2) : null;
    if (typeof val !== "string" || !/^-?\d+(\.\d{1,2})?$/.test(val)) return null;
    const negative = val.startsWith("-");
    const parts = val.replace(/^-/, "").split(".");
    const fen = Number(parts[0]) * 100 + Number((parts[1] || "").padEnd(2, "0"));
    return Number.isSafeInteger(fen) ? (negative ? -fen : fen) : null;
  },
  /* 把后端返回的图片字段切成可用数组，兼容逗号分隔与相对路径。 */
  splitImages(value) {
    if (!value) return [];
    if (Array.isArray(value)) return value.filter(Boolean);
    return String(value)
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
  },
  /* 统一的图片地址：远端绝对地址与本地相对路径都能直接请求。 */
  resolveImage(path) {
    if (!path) return "";
    if (path.startsWith("/avatars/")) return "/imgs" + path;
    if (/^https?:\/\//i.test(path)) return path;
    if (path.startsWith("/")) return path;
    return "/" + path;
  },
  /* 金额显示：分转元，保留两位小数。 */
  formatFen(fen) {
    if (fen === null || fen === undefined || fen === "") return "—";
    const value = Number(fen);
    if (!Number.isFinite(value)) return "—";
    return (value / 100).toFixed(2);
  },
};
