Life.mount({
  data() {
    return {
      form: { nickName: "", city: "", introduce: "", gender: "", birthday: "" },
      hasBirthday: false,
      today: new Date().toLocaleDateString("sv-SE"),
      password: { oldPassword: "", newPassword: "", confirm: "" },
      saving: false,
      uploading: false,
      changing: false,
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
        this.user = await Life.user();
        const info = (await axios.get("/user/info/" + this.user.id)).data || {};
        this.form = {
          nickName: this.user.nickName || "",
          city: info.city || "",
          introduce: info.introduce || "",
          gender: info.gender === undefined ? "" : info.gender,
          birthday: info.birthday || "",
        };
        this.hasBirthday = Boolean(info.birthday);
      } catch (e) {
        this.fail(e);
      } finally {
        this.loading = false;
      }
    },
    async save() {
      if (this.saving || this.uploading) return;
      this.error = "";
      this.notice = "";
      if (!this.form.nickName) {
        this.error = "请填写昵称。";
        return;
      }
      const payload = Object.assign({}, this.form);
      if (payload.gender === "") delete payload.gender;
      if (!payload.birthday) delete payload.birthday;
      this.saving = true;
      try {
        await axios.put("/user/info", payload);
        this.user.nickName = payload.nickName;
        this.hasBirthday = Boolean(payload.birthday);
        sessionStorage.removeItem("userInfo");
        this.notice = "资料已保存。";
      } catch (e) {
        this.fail(e);
      } finally {
        this.saving = false;
      }
    },
    async uploadAvatar(event) {
      const input = event.target,
        file = input.files[0];
      if (!file) return;
      if (
        !/\.(jpe?g|png|gif|webp)$/i.test(file.name) ||
        file.size > 10 * 1024 * 1024
      ) {
        this.error = "请选择 10MB 以内的 JPG、PNG、GIF 或 WebP 图片。";
        input.value = "";
        return;
      }
      this.uploading = true;
      this.error = "";
      this.notice = "";
      try {
        const data = new FormData();
        data.append("file", file);
        const raw = (await axios.post("/upload/avatar", data)).data;
        const path = raw.startsWith("/imgs/") ? raw : "/imgs" + raw;
        await axios.put("/user/info", { icon: path });
        this.user.icon = path;
        this.notice = "头像已更新。";
      } catch (e) {
        this.fail(e);
      } finally {
        this.uploading = false;
        input.value = "";
      }
    },
    async changePassword() {
      if (this.changing) return;
      this.error = "";
      this.notice = "";
      if (this.password.newPassword !== this.password.confirm) {
        this.error = "两次新密码不一致。";
        return;
      }
      if (
        !/[a-zA-Z]/.test(this.password.newPassword) ||
        !/[0-9]/.test(this.password.newPassword)
      ) {
        this.error = "新密码须包含字母和数字。";
        return;
      }
      this.changing = true;
      try {
        await axios.put("/user/password", {
          oldPassword: this.password.oldPassword,
          newPassword: this.password.newPassword,
        });
        this.password = { oldPassword: "", newPassword: "", confirm: "" };
        this.notice = "密码已修改。";
      } catch (e) {
        this.fail(e);
      } finally {
        this.changing = false;
      }
    },
  },
});
