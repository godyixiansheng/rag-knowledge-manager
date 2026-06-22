"""测评模块实现"""
from typing import List, Dict, Any
import json
from sklearn.metrics import ndcg_score
import numpy as np


class RAGASEvaluator:
    """RAGAS 测评器"""

    def __init__(self):
        pass

    def evaluate(self, questions: List[str], answers: List[str], contexts: List[List[Dict]], ground_truths: List[str]) -> Dict[str, float]:
        """执行 RAGAS 测评"""
        try:
            from ragas import evaluate
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            )
            from datasets import Dataset

            data = {
                "question": questions,
                "answer": answers,
                "contexts": [[ctx.get("content", "") for ctx in context_list] for context_list in contexts],
                "ground_truth": ground_truths,
            }

            dataset = Dataset.from_dict(data)
            result = evaluate(
                dataset,
                metrics=[
                    faithfulness,
                    answer_relevancy,
                    context_precision,
                    context_recall,
                ],
            )

            return result.to_dict()
        except Exception as e:
            return {"error": str(e)}


class RetrievalMetrics:
    """检索指标计算"""

    def __init__(self):
        pass

    def calculate_mrr(self, predictions: List[List[int]], labels: List[List[int]]) -> float:
        """计算 MRR@K"""
        mrr_sum = 0.0
        for pred, label in zip(predictions, labels):
            for rank, doc_id in enumerate(pred, 1):
                if doc_id in label:
                    mrr_sum += 1.0 / rank
                    break
        return mrr_sum / len(predictions) if predictions else 0.0

    def calculate_hit_rate(self, predictions: List[List[int]], labels: List[List[int]], k: int = 5) -> float:
        """计算 Hit@K"""
        hits = 0
        for pred, label in zip(predictions, labels):
            pred_k = pred[:k]
            if any(doc_id in label for doc_id in pred_k):
                hits += 1
        return hits / len(predictions) if predictions else 0.0

    def calculate_ndcg(self, predictions: List[List[float]], labels: List[List[int]]) -> float:
        """计算 NDCG@K"""
        ndcg_scores = []
        for pred, label in zip(predictions, labels):
            relevance = np.array([1 if i in label else 0 for i in range(len(pred))])
            pred_array = np.array(pred).reshape(1, -1)
            relevance_array = relevance.reshape(1, -1)
            ndcg_scores.append(ndcg_score(relevance_array, pred_array))
        return np.mean(ndcg_scores) if ndcg_scores else 0.0


class EvaluationRunner:
    """测评执行器"""

    def __init__(self):
        self.ragas_evaluator = RAGASEvaluator()
        self.retrieval_metrics = RetrievalMetrics()

    def run_full_evaluation(self, test_data: List[Dict]) -> Dict[str, Any]:
        """执行完整测评"""
        questions = [item["question"] for item in test_data]
        answers = [item["answer"] for item in test_data]
        contexts = [item["contexts"] for item in test_data]
        ground_truths = [item["ground_truth"] for item in test_data]
        predictions = [item["predictions"] for item in test_data]
        labels = [item["labels"] for item in test_data]

        ragas_result = self.ragas_evaluator.evaluate(questions, answers, contexts, ground_truths)
        mrr = self.retrieval_metrics.calculate_mrr(predictions, labels)
        hit_rate = self.retrieval_metrics.calculate_hit_rate(predictions, labels)

        return {
            "ragas": ragas_result,
            "retrieval": {
                "mrr": mrr,
                "hit_rate": hit_rate,
            },
            "summary": {
                "total_samples": len(test_data),
                "average_ragas_score": ragas_result.get("faithfulness", 0) * 0.25 +
                                     ragas_result.get("answer_relevancy", 0) * 0.25 +
                                     ragas_result.get("context_precision", 0) * 0.25 +
                                     ragas_result.get("context_recall", 0) * 0.25,
            },
        }

    def save_results(self, results: Dict[str, Any], output_path: str):
        """保存测评结果"""
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
