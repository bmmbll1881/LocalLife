const assert = require("node:assert/strict");
const fs = require("node:fs");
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

async function realModelRounds(page, reportPath) {
  const rounds = [];
  const candidates = [
    ["美食", "100", "120"],
    ["美食", "50", "100"],
    ["美食", "75", "90"],
    ["休闲", "60", "100"],
  ];
  const modelHeader = (response, key) => {
    const raw = response.headers()[`x-locallife-model-${key}`];
    return raw === undefined ? null : Number(raw);
  };
  try {
    for (let index = 0; index < 20; index += 1) {
      const [preference, budget, bill] = candidates[index % candidates.length];
      if (index > 0) await page.getByRole("button", { name: "开始新会话" }).click();
      await page.getByLabel("想找的店铺类型").fill(preference);
      await page.getByLabel("用餐人数", { exact: true }).fill("2");
      await page.getByLabel("人均预算（元）").fill(budget);
      const details = page.locator("details").filter({ hasText: "位置与消费情景" });
      if (await details.getAttribute("open") === null) await details.locator("summary").click();
      await page.getByLabel("预计整桌消费（元）").fill(bill);
      await page.getByRole("checkbox", { name: "按符合优惠规则的情景估算" }).check();
      await page.getByRole("checkbox", { name: "启用模型规划（实验）" }).check();
      const started = performance.now();
      const [response] = await Promise.all([
        page.waitForResponse(r => r.url().endsWith("/api/agent/turn") && r.request().method() === "POST", { timeout: 40000 }),
        page.getByRole("button", { name: "查看建议" }).click(),
      ]);
      const payload = await response.json();
      const decision = payload.data?.decision;
      const row = {
        round: index + 1, http: response.status(), duration_ms: Math.round(performance.now() - started),
        status: decision?.status ?? null, tool_calls: decision?.tool_calls ?? null,
        errors: (decision?.errors ?? []).map(error => error.code),
        model_calls: modelHeader(response, "calls"), model_attempts: modelHeader(response, "attempts"),
        usage_responses: modelHeader(response, "usage-responses"),
        input_tokens: modelHeader(response, "input-tokens"), output_tokens: modelHeader(response, "output-tokens"),
        ui_ok: false,
      };
      rounds.push(row);
      assert.equal(response.request().postDataJSON().orchestration, "model_planner");
      if (response.ok() && decision?.status === "completed") {
        await page.getByRole("heading", { name: "第 1 轮建议" }).waitFor({ timeout: 5000 });
        if (index % candidates.length === 0) {
          await page.getByText(/情景总额 ¥110\.00/).waitFor({ timeout: 5000 });
          const citation = page.getByRole("link", { name: "Fixture review" });
          assert.equal(await citation.getAttribute("href"), "/blog-detail.html?id=101");
        }
        row.ui_ok = true;
      }
    }
  } finally {
    fs.writeFileSync(reportPath, JSON.stringify({
      observed_at: new Date().toISOString(), planned_rounds: 20, rounds,
      retries: rounds.reduce((sum, row) => sum + Math.max(0, row.model_attempts - row.model_calls), 0),
      errors: rounds.filter(row => !row.ui_ok || row.errors.length > 0).length,
      billed_cost: null,
    }, null, 2) + "\n");
  }
  assert.equal(rounds.length, 20);
  assert.ok(rounds.every(row => row.ui_ok && row.model_attempts > 0 && row.errors.length === 0));
}

async function plannerUnavailable(page, reportPath, pageErrors) {
  const report = { observed_at: new Date().toISOString(), mode: "planner_unavailable_browser", rounds: [] };
  try {
    await page.getByLabel("想找的店铺类型").fill("美食");
    await page.getByLabel("用餐人数", { exact: true }).fill("2");
    await page.getByLabel("人均预算（元）").fill("100");
    const details = page.locator("details").filter({ hasText: "位置与消费情景" });
    if (await details.getAttribute("open") === null) await details.locator("summary").click();
    const toggle = page.getByRole("checkbox", { name: "启用模型规划（实验）" });
    assert.equal(await toggle.isChecked(), false);
    await toggle.check();
    const started = performance.now();
    const [response] = await Promise.all([
      page.waitForResponse(r => r.url().endsWith("/api/agent/turn") && r.request().method() === "POST", { timeout: 20000 }),
      page.getByRole("button", { name: "查看建议" }).click(),
    ]);
    const row = {
      orchestration: response.request().postDataJSON().orchestration, http: response.status(),
      error_code: response.headers()["x-locallife-agent-error"] ?? null,
      duration_ms: Math.round(performance.now() - started), message_visible: false,
      retry_offered: false, form_enabled: false, toggle_checked: null,
    };
    report.rounds.push(row);
    assert.equal(row.orchestration, "model_planner");
    assert.equal(row.http, 503);
    assert.equal(row.error_code, "model_unavailable");
    await page.getByRole("alert").getByText("模型规划暂不可用。请取消勾选「启用模型规划（实验）」后重新提交。").waitFor();
    row.message_visible = true;
    row.retry_offered = await page.getByRole("button", { name: "重试本轮" }).count() > 0;
    row.form_enabled = !(await page.getByRole("button", { name: "查看建议" }).isDisabled());
    row.toggle_checked = await toggle.isChecked();
    assert.equal(row.retry_offered, false);
    assert.equal(row.form_enabled, true);
    assert.equal(row.toggle_checked, true);

    await toggle.uncheck();
    const retryStarted = performance.now();
    const [recovered] = await Promise.all([
      page.waitForResponse(r => r.url().endsWith("/api/agent/turn") && r.request().method() === "POST", { timeout: 20000 }),
      page.getByRole("button", { name: "查看建议" }).click(),
    ]);
    const retryRow = {
      orchestration: recovered.request().postDataJSON().orchestration, http: recovered.status(),
      error_code: recovered.headers()["x-locallife-agent-error"] ?? null,
      duration_ms: Math.round(performance.now() - retryStarted), recovered: false,
    };
    report.rounds.push(retryRow);
    assert.equal(retryRow.orchestration, "pipeline");
    assert.equal(retryRow.http, 200);
    await page.getByRole("heading", { name: "第 1 轮建议" }).waitFor();
    await page.getByRole("link", { name: "美食小馆" }).waitFor();
    assert.equal(await page.getByRole("alert").count(), 0);
    retryRow.recovered = true;
  } finally {
    report.page_errors = pageErrors;
    if (reportPath) fs.writeFileSync(reportPath, JSON.stringify(report, null, 2) + "\n");
  }
  assert.equal(report.rounds.length, 2);
  assert.equal(report.rounds[0].message_visible, true);
  assert.equal(report.rounds[1].recovered, true);
}

async function memoryAndRestore(browser, page, reportPath) {
  const checks = [];
  const phone = "13900000019";
  let secondDevice;
  try {
    await page.getByText("会话与长期记忆", { exact: true }).click();
    await page.getByLabel("常用店铺类型").fill("美食");
    await page.getByLabel("偏好预算（元/人）").fill("100");
    await page.getByLabel("饮食偏好或忌口").fill("不吃花生");
    await page.getByRole("button", { name: "保存偏好" }).click();
    await page.getByText("已保存长期偏好。", { exact: true }).waitFor();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    checks.push("save_profile_and_mobile_width");

    await page.getByText("会话与长期记忆", { exact: true }).click();
    await page.getByLabel("用餐人数", { exact: true }).fill("2");
    await page.getByRole("checkbox", { name: "本轮使用长期记忆" }).check();
    await page.getByRole("button", { name: "查看建议" }).click();
    await page.getByText("本轮人均预算 ¥100.00", { exact: true }).waitFor();
    await page.getByText("饮食偏好：不吃花生，商铺适用性待核实", { exact: false }).waitFor();
    assert.equal(await page.getByLabel("想找的店铺类型").inputValue(), "");
    checks.push("use_profile_without_promoting_to_explicit_input");

    secondDevice = await browser.newContext({ baseURL: process.argv[2], viewport: { width: 390, height: 844 } });
    const restored = await secondDevice.newPage();
    restored.on("pageerror", error => { throw error; });
    await restored.goto("/decision.html");
    await login(restored, phone);
    await restored.getByText("会话与长期记忆", { exact: true }).click();
    await restored.getByRole("button", { name: "查找会话" }).click();
    await restored.getByRole("button", { name: /恢复.*1 轮/ }).click();
    await restored.getByRole("heading", { name: "第 1 轮建议" }).waitFor();
    assert.equal(await restored.getByLabel("用餐人数", { exact: true }).inputValue(), "2");
    checks.push("find_and_restore_from_new_browser_context");

    await restored.getByRole("button", { name: "查看保存的记忆" }).click();
    await restored.getByRole("button", { name: "删除偏好", exact: true }).click();
    await restored.getByText("已删除这条记忆。", { exact: true }).waitFor();
    await restored.getByRole("checkbox", { name: "本轮使用长期记忆" }).check();
    await restored.getByRole("button", { name: "提交调整" }).click();
    await restored.getByText("请告诉我你的想找的商铺类型或名称。", { exact: true }).waitFor();
    assert.equal(await restored.getByText("来源：长期偏好", { exact: false }).count(), 0);
    checks.push("delete_and_continue_without_recalling_profile");

    await restored.getByLabel("想找的店铺类型").fill("美食");
    await restored.getByRole("button", { name: "提交调整" }).click();
    await restored.getByRole("heading", { name: "第 3 轮建议" }).waitFor();
    await restored.getByRole("button", { name: "查看保存的记忆" }).click();
    await restored.getByRole("button", { name: "删除这条决策摘要", exact: true }).waitFor();
    await restored.getByRole("button", { name: "清空决策摘要" }).click();
    await restored.getByText("已清空保存的决策摘要。", { exact: true }).waitFor();
    await restored.getByRole("button", { name: "查找会话" }).click();
    await restored.getByRole("button", { name: "删除会话", exact: true }).click();
    await restored.getByText("已删除这条会话。", { exact: true }).waitFor();
    await restored.getByRole("heading", { name: "商铺建议", exact: true }).waitFor();
    assert.equal(await restored.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    checks.push("clear_episodes_and_delete_session");
  } finally {
    if (secondDevice) await secondDevice.close();
    fs.writeFileSync(reportPath, JSON.stringify({ checks, passed: checks.length === 5 }, null, 2) + "\n");
  }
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
    if (process.argv[3] === "--planner-unavailable") {
      await plannerUnavailable(page, process.argv[4], pageErrors);
      assert.deepEqual(pageErrors, []);
      return;
    }
    if (process.argv[3] === "--memory") {
      await memoryAndRestore(browser, page, process.argv[4]);
      assert.deepEqual(pageErrors, []);
      return;
    }
    if (process.argv[3] === "--youju") {
      await page.getByLabel("想找的店铺类型").fill("美食");
      await page.getByLabel("用餐人数", { exact: true }).fill("2");
      await page.getByLabel("人均预算（元）").fill("100");
      await page.getByRole("button", { name: "查看建议" }).click();
      await page.getByText(/知识库原文 · 未经商户核验/).first().waitFor({ timeout: 35000 });
      await page.getByRole("link", { name: "Fixture review" }).waitFor();
      assert.deepEqual(pageErrors, []);
      console.log("Browser passed: cited Youju original chunk and first-party review appear together.");
      return;
    }
    if (process.argv[3]) {
      await realModelRounds(page, process.argv[3]);
      assert.deepEqual(pageErrors, []);
      return;
    }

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
      } else if (inject === "budget-timeout") {
        await route.fulfill({
          status: 504, headers: { "X-LocalLife-Agent-Error": "timeout" },
          json: { success: false, errorMsg: "决策运行时间已达上限。" },
        });
      } else if (inject === "lost-response") {
        const response = await route.fetch();
        assert.equal(response.status(), 200);
        await route.fulfill({ status: 504, json: { success: false, errorMsg: "等待结果超时。" } });
      } else if (inject === "verification") {
        const response = await route.fetch();
        assert.equal(response.status(), 200);
        const payload = await response.json();
        payload.data.decision.suggestions = [];
        payload.data.decision.errors = [{ code: "verify_failed", scope: "shop:1", message: "建议未通过校验。" }];
        await route.fulfill({ response, json: payload });
      } else if (inject === "auth-error") {
        await route.fulfill({
          status: 200,
          headers: { "X-LocalLife-Agent-Error": "auth_error" },
          json: {
            success: true,
            data: {
              session_id: "s-auth",
              turn_index: 1,
              conditions: { people: 2, preference_text: "美食" },
              bill_amount_fen: null,
              conditions_confirmed: false,
              orchestration: "pipeline",
              decision: {
                status: "failed",
                missing: [],
                question: null,
                matched_type: null,
                candidates: [],
                evidence: [],
                vouchers: [],
                expenses: [],
                suggestions: [],
                limitations: [],
                errors: [{ code: "auth_error", scope: "resolve_category", message: "业务接口拒绝了当前身份或权限。" }],
                steps: [],
                tool_calls: 1,
              },
            },
          },
        });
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
    assert.equal(attempts[0].body.orchestration, "pipeline");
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
    failure = "budget-timeout";
    await adjust.click();
    await page.getByRole("alert").getByText(/请调整条件后重新提交/).waitFor();
    const retry = page.getByRole("button", { name: "重试本轮" });
    assert.equal(await retry.count(), 0);
    assert.equal(await adjust.isEnabled(), true);
    assert.equal(await page.getByLabel("人均预算（元）").inputValue(), "50");

    failure = "conflict";
    await adjust.click();
    await page.getByRole("alert").getByText(/正在执行/).waitFor();
    failure = "lost-response";
    await retry.click();
    await page.getByRole("alert").getByText(/超时/).waitFor();
    await page.reload();
    await retry.click();
    await page.getByRole("heading", { name: "第 3 轮建议" }).waitFor();
    assert.notEqual(attempts[2].key, attempts[3].key);
    assert.deepEqual(attempts[3], attempts[4]);
    assert.deepEqual(attempts[4], attempts[5]);
    assert.equal(attempts.length, 6);
    assert.equal(await page.getByRole("link", { name: "美食小馆" }).count(), 0);
    assert.equal(await page.getByRole("link", { name: "美食烧烤" }).count(), 0);
    await page.getByRole("link", { name: "美食展馆" }).waitFor();
    failure = "verification";
    await adjust.click();
    await page.getByText("本轮未能给出可用建议，请查看下方问题。").waitFor();
    await page.getByText("建议未通过校验。").waitFor();
    await page.getByLabel("想找的店铺类型").fill("美食小馆");
    await page.getByLabel("人均预算（元）").fill("0");
    await adjust.click();
    await page.getByText("找到的候选商铺登记人均价均超过预算，可以调整预算后再试。").waitFor();
    await page.getByText("本轮候选商铺的登记人均价均超过预算，已跳过优惠评估。").waitFor();
    assert.equal(await page.getByText("本轮没有可推荐的商铺，可以调整条件再试。").count(), 0);
    await page.getByLabel("人均预算（元）").fill("");
    await adjust.click();
    await page.getByRole("link", { name: "美食小馆" }).waitFor();
    assert.deepEqual(attempts.at(-1).body.clear_fields, ["budget_per_person_fen"]);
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
    await page.getByLabel("想找的店铺类型").fill("美食");
    await page.getByLabel("用餐人数", { exact: true }).fill("2");
    failure = "auth-error";
    await page.getByRole("button", { name: "查看建议" }).click();
    await page.waitForURL("**/login.html?next=*");
    assert.equal(await page.evaluate(() => sessionStorage.getItem("token")), null);
    assert.equal(attempts.length, 11);
    assert.deepEqual(pageErrors, []);
    console.log("Browser passed: login, follow-up, duplicate guard, evidence, estimate, refresh, budget timeout, persisted replay, verification feedback, turn limit, account isolation, mobile width.");
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
