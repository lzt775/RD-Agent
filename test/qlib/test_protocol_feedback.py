import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from rdagent.scenarios.qlib.developer.feedback import IMPORTANT_METRICS, QlibModelExperiment2Feedback, opening_gap_review
from rdagent.scenarios.qlib.experiment.workspace import QlibFBWorkspace
from rdagent.scenarios.qlib.proposal.model_proposal import model_design_guidance


class ProtocolFeedbackTest(unittest.TestCase):
    def test_workspace_preserves_non_epoch_training_logs_and_saved_metrics(self):
        module = "rdagent.scenarios.qlib.experiment.workspace."
        with TemporaryDirectory() as tmp, patch.dict(os.environ, RD_ETF_PROTOCOL=""), patch(
            module + "MODEL_COSTEER_SETTINGS", env_type="conda"
        ), patch(module + "QlibCondaEnv") as runner, patch(module + "logger.log_object"):
            folder = Path(tmp)
            pd.DataFrame({"returns": [.01]}).to_parquet(folder / "ret.parquet")
            pd.Series({"IC": .125}).to_csv(folder / "qlib_res.csv")
            fixture = SimpleNamespace(workspace_path=folder)
            for raw, displayed in (
                ("Ridge fit: 315 rows", "Ridge fit: 315 rows"),
                ("fitting\nEpoch1: train 1.2e-3, valid -0.4\ndone", "Epoch1: train 1.2e-3, valid -0.4"),
            ):
                with self.subTest(raw=raw):
                    runner.return_value.check_output.side_effect = [raw, "report complete"]
                    metrics, log = QlibFBWorkspace.execute(fixture)
                    self.assertEqual(metrics["IC"], .125)
                    self.assertEqual(displayed, log)
                    self.assertTrue((folder / "ret.parquet").is_file())

    def test_general_and_account_model_review_receive_their_metrics_once(self):
        exp = Mock(hypothesis=Mock(hypothesis="hypothesis", reason="reason"), sub_tasks=[Mock()],
                   sub_workspace_list=[Mock(file_dict={"model.py":"model code"})], stdout="train log")
        exp.result = pd.Series(dict(zip(IMPORTANT_METRICS, [0.1, 0.02, -0.03])), name="0")
        exp.result["gain_pp"] = -0.8
        trace = Mock()
        trace.get_sota_hypothesis_and_experiment.return_value = (None,None)
        reviewer = QlibModelExperiment2Feedback(Mock())
        for account in (False, True):
            with self.subTest(account=account), patch.dict(os.environ, clear=False), patch(
                "rdagent.utils.agent.tpl.logger.log_object"), patch(
                "rdagent.scenarios.qlib.developer.feedback.APIBackend") as backend:
                os.environ["RD_ETF_PROTOCOL"] = "fixture" if account else ""
                os.environ.pop("RD_OPENING_GAP", None)
                completion = backend.return_value.build_messages_and_create_chat_completion
                completion.return_value = json.dumps({"Decision":False,"Reasoning":"model result"})
                feedback = reviewer.generate_feedback(exp,trace)
                completion.assert_called_once()
                prompt = completion.call_args.kwargs["user_prompt"]
                self.assertEqual("gain_pp" in prompt, account)
                self.assertIn("train log", prompt)
                self.assertFalse(feedback.decision)

    def test_training_scope_and_dated_factor_groups_follow_the_protocol(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, clear=False):
            folder = Path(tmp)
            protocol = folder/"etf_protocol.json"
            protocol.write_text(json.dumps({"ticker":"515050", "evaluation_version":2,
                "periods":{"train":["2025-01-01","2025-12-31"],"valid":["2026-01-05","2026-01-06"]},
                "coverage":{"train":{"sessions":236,"high_opens":99},"test":{"high_opens":97531}}}))
            os.environ.update(RD_OPENING_GAP="1", RD_ETF_PROTOCOL=str(protocol))
            os.environ.pop("RD_TRAINING_CONTEXT", None)
            guidance = model_design_guidance()
            self.assertIn("236",guidance)
            self.assertNotIn("97531",guidance)
            days = pd.to_datetime(["2026-01-05","2026-01-06"])
            ledger = pd.DataFrame(dict(gap=[.01,.02],score=[-1,1],model_order=[1,0],all_high_order=[1,1],
                                       label=[.01,-.02]),index=days)
            ledger.to_csv(folder/"auction_daily.csv",index_label="date")
            index = pd.MultiIndex.from_product([days,["SH515050","SH588170"]],names=["datetime","instrument"])
            pd.DataFrame({("feature","f"):[1,-1,1,-1]}, index=index).to_parquet(folder/"combined_factors_df.parquet")
            exp = SimpleNamespace(experiment_workspace=SimpleNamespace(workspace_path=folder),result=None)
            review = json.loads(opening_gap_review(exp).splitlines()[-1])
            self.assertEqual(review["因子分组标的"],"SH515050")
            self.assertEqual(review["高开日因子分组"]["f"]["大于零"]["有效天数"],2)
            ledger.index = pd.to_datetime(["2026-01-05","2026-01-07"])
            ledger.to_csv(folder/"auction_daily.csv",index_label="date")
            with self.assertRaisesRegex(ValueError,"验证段"):
                opening_gap_review(exp)
