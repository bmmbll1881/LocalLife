import unittest

from pydantic import ValidationError

from app.agent.tasks import AgentRole, TaskRequest, TaskResult


class TaskContractTests(unittest.TestCase):
    def test_roles(self):
        self.assertEqual([role.value for role in AgentRole], [
            "shop_discovery", "evidence", "voucher", "verification",
        ])

    def test_request_depth_is_fixed(self):
        self.assertEqual(TaskRequest(task_id="x", role=AgentRole.EVIDENCE,
                                     payload={}).depth, 1)
        with self.assertRaises(ValidationError):
            TaskRequest(task_id="x", role=AgentRole.EVIDENCE, depth=2, payload={})

    def test_result_data_is_role_scoped(self):
        with self.assertRaises(ValidationError):
            TaskResult(task_id="x", role=AgentRole.EVIDENCE,
                       data={"candidates": []})

    def test_required_task_id_and_status(self):
        with self.assertRaises(ValidationError):
            TaskRequest(role=AgentRole.EVIDENCE, payload={})
        with self.assertRaises(ValidationError):
            TaskResult(task_id="x", role=AgentRole.EVIDENCE, status="other")

    def test_errors_require_code_scope_and_message(self):
        with self.assertRaises(ValidationError):
            TaskResult(task_id="x", role=AgentRole.EVIDENCE, errors=[{"code": "x"}])
