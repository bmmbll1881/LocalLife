const assert = require("node:assert/strict");
const { chromium } = require("playwright");

async function login(page, phone) {
  await page.waitForURL("**/login.html?next=*");
  await page.getByLabel("手机号").fill(phone);
  await page.getByRole("button", { name: "发送验证码" }).click();
  const hint = await page.getByText(/本次验证码/).textContent();
  await page.getByPlaceholder("6 位验证码").fill(hint.match(/\d{6}/)[0]);
  await page.getByRole("checkbox").check();
  await page.getByRole("button", { name: "登录", exact: true }).click();
  await page.waitForURL("**/decision.html");
}

async function main() {
  const browser = await chromium.launch({ channel: process.env.LOCALLIFE_BROWSER_CHANNEL || "msedge" });
  try {
    const page = await browser.newPage({ baseURL: process.argv[2], viewport: { width: 390, height: 844 } });
    const pageErrors = [];
    page.on("pageerror", error => pageErrors.push(error.message));
    await page.goto("/");
    await page.getByRole("link", { name: "按预算找店" }).click();
    await login(page, "13900000019");

    const attempts = [];
    let failure;
    await page.route("**/api/agent/turn", async route => {
      const request = route.request();
      attempts.push({ key: request.headers()["idempotency-key"], body: request.postDataJSON() });
      const inject = failure;
      failure = null;
      if (inject === "conflict") {
        await route.fulfill({ status: 409, json: { success: false, errorMsg: "该会话已有正在执行的轮次。" } });
      } else if (inject === "limit") {
        await route.fulfill({ status: 409, headers: { "X-LocalLife-Agent-Error": "max_turns_exceeded" }, json: { success: false, errorMsg: "会话轮次已达上限。" } });
      } else if (inject === "timeout") {
        const response = await route.fetch();
        assert.equal(response.status(), 200);
        await route.fulfill({ status: 504, json: { success: false, errorMsg: "等待结果超时。" } });
      } else {
        await route.continue();
      }
    });

    await page.getByLabel("想找的店铺类型").fill("美食");
    await page.getByRole("button", { name: "查看建议" }).evaluate(button => {
      const form = button.form;
      form.requestSubmit();
      form.requestSubmit();
    });
    await page.getByText("请告诉我你的用餐人数。").waitFor();
    assert.equal(attempts.length, 1);
    await page.getByLabel("用餐人数", { exact: true }).fill("2");
    await page.getByLabel("人均预算（元）").fill("100");
    await page.getByText("位置与消费情景").click();
    await page.getByLabel("预计整桌消费（元）").fill("120");
    await page.getByRole("checkbox", { name: "按符合优惠规则的情景估算" }).check();
    const adjust = page.getByRole("button", { name: "提交调整" });
    await adjust.click();
    await page.getByRole("heading", { name: "第 2 轮建议" }).waitFor();
    const evidence = page.getByRole("link", { name: "Fixture review" });
    assert.equal(await evidence.getAttribute("href"), "/blog-detail.html?id=101");
    await page.getByText("用户笔记 · 未经商户核验", { exact: false }).waitFor();
    await page.getByText(/情景总额 ¥110\.00/).waitFor();
    await page.getByText("Fixture terms", { exact: true }).waitFor();
    await page.getByText("本轮评估时在资料标注的有效期内 · 使用资格未核验").waitFor();
    assert.equal(await page.getByRole("link", { name: "美食烧烤" }).count(), 0);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);

    await page.reload();
    await page.getByRole("heading", { name: "第 2 轮建议" }).waitFor();
    await evidence.waitFor();
    assert.equal(attempts.length, 2);

    await page.getByLabel("人均预算（元）").fill("50");
    failure = "conflict";
    await adjust.click();
    await page.getByRole("alert").getByText(/正在执行/).waitFor();
    failure = "timeout";
    const retry = page.getByRole("button", { name: "重试本轮" });
    await retry.click();
    await page.getByRole("alert").getByText(/超时/).waitFor();
    await page.reload();
    await retry.click();
    await page.getByRole("heading", { name: "第 3 轮建议" }).waitFor();
    assert.deepEqual(attempts[2], attempts[3]);
    assert.deepEqual(attempts[3], attempts[4]);
    assert.equal(attempts.length, 5);
    assert.equal(await page.getByRole("link", { name: "美食小馆" }).count(), 0);
    assert.equal(await page.getByRole("link", { name: "美食烧烤" }).count(), 0);
    await page.getByRole("link", { name: "美食展馆" }).waitFor();
    failure = "limit";
    await adjust.click();
    await page.getByRole("alert").getByText(/请开始新会话/).waitFor();
    assert.equal(await retry.count(), 0);
    await page.reload();
    await page.getByRole("alert").getByText(/请开始新会话/).waitFor();
    assert.equal(await adjust.isDisabled(), true);
    await page.evaluate(() => sessionStorage.removeItem("token"));
    await page.reload();
    await login(page, "13900000020");
    await page.getByRole("heading", { name: "商铺建议", exact: true }).waitFor();
    assert.equal(await page.getByLabel("人均预算（元）").inputValue(), "");
    assert.equal(attempts.length, 6);
    assert.deepEqual(pageErrors, []);
    console.log("Browser passed: login, follow-up, duplicate guard, evidence, estimate, refresh, 409/504 retry and persisted replay, budget adjustment, turn limit, account isolation, mobile width.");
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
