/* 共享前端组件与工具：底部标签栏、页面外壳、图标、图片降级。 */

/* 图片降级：远程图 404 或不存在时，换成本地可用的真实素材，
   不留下空视觉框或破图图标。 */
const IMAGE_FALLBACKS = {
  shop: "/imgs/placeholder.svg",
  blog: "/imgs/placeholder.svg",
  avatar: "/imgs/icons/default-icon.png",
};

function imageFallback(kind) {
  return IMAGE_FALLBACKS[kind] || IMAGE_FALLBACKS.blog;
}

/* 把后端返回的图片字段切成可用数组：兼容逗号分隔、相对路径与空值。 */
function splitImages(value) {
  if (!value) return [];
  if (Array.isArray(value)) return value.filter(Boolean);
  return String(value)
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
}

/* 后端存的是相对路径，统一成浏览器可直接请求的路径。 */
function resolveImage(path) {
  if (!path) return "";
    if (path.startsWith("/avatars/")) return "/imgs" + path;
  if (/^https?:\/\//i.test(path)) return path;
  if (path.startsWith("/")) return path;
  return "/" + path;
}

/* 图标系统：统一笔画的自绘 SVG，不使用 Unicode 字形或 emoji 冒充图标。 */
const ICONS = {
  home: '<path d="M3 10.2 12 3l9 7.2V20a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/>',
  nearby: '<path d="M12 21s7-6.3 7-11a7 7 0 1 0-14 0c0 4.7 7 11 7 11z"/><circle cx="12" cy="10" r="2.6"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  message: '<path d="M21 12a8 8 0 0 1-11.6 7.1L3 21l1.9-6.4A8 8 0 1 1 21 12z"/>',
  user: '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>',
  back: '<path d="M15 5l-7 7 7 7"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
  heart: '<path d="M12 20s-7.5-4.6-7.5-9.4A4.1 4.1 0 0 1 12 8a4.1 4.1 0 0 1 7.5 2.6c0 4.8-7.5 9.4-7.5 9.4z"/>',
  pin: '<path d="M12 21s7-6.3 7-11a7 7 0 1 0-14 0c0 4.7 7 11 7 11z"/><circle cx="12" cy="10" r="2.6"/>',
  camera: '<path d="M3 8h4l2-2h6l2 2h4v12H3z"/><circle cx="12" cy="13" r="3.6"/>',
  eye: '<path d="M2 12s3.8-6.5 10-6.5S22 12 22 12s-3.8 6.5-10 6.5S2 12 2 12z"/><circle cx="12" cy="12" r="2.8"/>',
  lock: '<rect x="4.5" y="10.5" width="15" height="10" rx="2"/><path d="M8 10.5V7a4 4 0 0 1 8 0v3.5"/>',
  key: '<circle cx="8" cy="14" r="4"/><path d="M11 11.5 21 3M17 7l2.5 2.5M14.5 9.5 17 12"/>',
  shield: '<path d="M12 3 20 6v6c0 4.4-3.3 8.2-8 9.4C7.3 20.2 4 16.4 4 12V6z"/>',
  clock: '<circle cx="12" cy="12" r="8.5"/><path d="M12 7v5.2l3.4 2"/>',
  check: '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
  close: '<path d="M6 6l12 12M18 6 6 18"/>',
};

/* 统一的图标渲染：stroke 风格，24 网格。 */
Vue.component("icon", {
  template: '<svg class="icon-svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" v-html="path"></svg>',
  props: {
    name: { type: String, required: true },
  },
  computed: {
    path() {
      return ICONS[this.name] || "";
    },
  },
});

/* 底部标签栏：每个入口都有真实可达的页面。 */
Vue.component("tabBar", {
  template: `
    <nav class="tabbar" aria-label="主导航">
      <button class="tabbar-item" type="button" :aria-current="activeBtn === 1 ? 'page' : null" @click="go('/index.html')">
        <icon name="home"></icon>
        <span>首页</span>
      </button>
      <button class="tabbar-item" type="button" :aria-current="activeBtn === 2 ? 'page' : null" @click="go('/shop-map.html')">
        <icon name="nearby"></icon>
        <span>附近</span>
      </button>
      <button class="tabbar-item" type="button" @click="go('/blog-edit.html')">
        <span class="tabbar-compose"><icon name="plus"></icon></span>
        <span class="visually-hidden">发笔记</span>
      </button>
      <button class="tabbar-item" type="button" :aria-current="activeBtn === 3 ? 'page' : null" @click="go('/messages.html')">
        <icon name="message"></icon>
        <span>消息</span>
      </button>
      <button class="tabbar-item" type="button" :aria-current="activeBtn === 4 ? 'page' : null" @click="go('/info.html')">
        <icon name="user"></icon>
        <span>我的</span>
      </button>
    </nav>
  `,
  props: {
    activeBtn: { type: Number, default: 0 },
  },
  methods: {
    go(url) {
      location.href = url;
    },
  },
});
