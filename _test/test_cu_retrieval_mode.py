import unittest

from trajectory.retrieval.cu_retrieval.cu_matcher import CURetriever
from trajectory.retrieval.cu_retrieval.schemas import StateCandidate, TransitionCandidate


class FakeCUStore:
    def __init__(self):
        self.warnings = []
        self.transition_search_count = 0
        self.units = {
            "cu_00001": {"cu_id": "cu_00001", "execution_count": 2},
            "cu_00002": {"cu_id": "cu_00002", "execution_count": 1},
        }

    def search_by_text(self, query_text, top_k):
        return [
            StateCandidate(
                cu_id="cu_00001",
                canonical_unit=self.units["cu_00001"],
                similarity_score=0.9,
            )
        ]

    def get_transition_candidates(self, cu_id, top_k):
        self.transition_search_count += 1
        return [
            TransitionCandidate(
                cu_id="cu_00002",
                canonical_unit=self.units["cu_00002"],
                transition_count=3,
            )
        ]


class CURetrievalModeTest(unittest.TestCase):
    def test_dual_mode_uses_both_channels(self):
        store = FakeCUStore()

        result = CURetriever(store, retrieval_mode="dual").retrieve(
            "open settings",
            last_selected_cu_id="cu_00000",
        )

        self.assertEqual(store.transition_search_count, 1)
        self.assertEqual([item.cu_id for item in result.state_candidates], ["cu_00001"])
        self.assertEqual([item.cu_id for item in result.transition_candidates], ["cu_00002"])
        self.assertEqual(
            [item.cu_id for item in result.merged_candidates],
            ["cu_00001", "cu_00002"],
        )

    def test_intent_only_mode_skips_transition_channel(self):
        store = FakeCUStore()

        result = CURetriever(store, retrieval_mode="intent_only").retrieve(
            "open settings",
            last_selected_cu_id="cu_00000",
        )

        self.assertEqual(store.transition_search_count, 0)
        self.assertEqual(result.transition_candidates, [])
        self.assertEqual([item.cu_id for item in result.merged_candidates], ["cu_00001"])
        self.assertEqual(result.merged_candidates[0].source, "state_similarity")

    def test_invalid_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported CU retrieval mode"):
            CURetriever(FakeCUStore(), retrieval_mode="unsupported")


if __name__ == "__main__":
    unittest.main()
