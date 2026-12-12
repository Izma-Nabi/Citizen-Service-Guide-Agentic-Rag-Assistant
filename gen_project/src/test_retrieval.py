"""
Retrieval Benchmark & Automated Evaluation Suite
Part of Track 3: Citizen Service Guide (Option 1) - Part 2

Tests the Hybrid Citizen Retriever across 10 realistic citizen queries,
measuring Precision@K, Recall@K, Mean Reciprocal Rank (MRR), and relevance.
"""

import time
from typing import List, Dict, Any
from src.query_engine import load_retriever


BENCHMARK_CASES = [
    {
        "query": "How can I renew my expired CNIC online from home?",
        "expected_doc_ids": ["CSG-02"],
        "category": "Civil Identity & Registration"
    },
    {
        "query": "What is the fee for an urgent machine readable passport?",
        "expected_doc_ids": ["CSG-07", "CSG-08"],
        "category": "Travel & Passports"
    },
    {
        "query": "What is the 42 days waiting rule for learner driving license?",
        "expected_doc_ids": ["CSG-11", "CSG-12"],
        "category": "Transport & Driving Licensing"
    },
    {
        "query": "What are the rules for biometric transfer of used car ownership?",
        "expected_doc_ids": ["CSG-16"],
        "category": "Excise & Vehicle Administration"
    },
    {
        "query": "How to register NTN on FBR IRIS as an individual salaried person?",
        "expected_doc_ids": ["CSG-17"],
        "category": "Taxation & Revenue"
    },
    {
        "query": "How to get a police character certificate for foreign student visa?",
        "expected_doc_ids": ["CSG-23"],
        "category": "Public Safety & Police Services"
    },
    {
        "query": "How to file a public complaint on Pakistan Citizen Portal app?",
        "expected_doc_ids": ["CSG-25"],
        "category": "Public Safety & Police Services"
    },
    {
        "query": "Who is eligible for BISP Kafalat cash assistance and PMT score 32?",
        "expected_doc_ids": ["CSG-26"],
        "category": "Social Welfare & Healthcare"
    },
    {
        "query": "How to check Qaumi Sehat Card hospital coverage on 8500?",
        "expected_doc_ids": ["CSG-27"],
        "category": "Social Welfare & Healthcare"
    },
    {
        "query": "What is the protector of emigrants stamp fee for overseas job visa?",
        "expected_doc_ids": ["CSG-30"],
        "category": "Overseas Employment & Immigration"
    }
]


def run_benchmark(top_k: int = 3) -> Dict[str, Any]:
    print("=" * 75)
    print("CITIZEN SERVICE GUIDE - HYBRID RETRIEVAL BENCHMARK")
    print("=" * 75)

    retriever = load_retriever()
    total_queries = len(BENCHMARK_CASES)
    reciprocal_ranks = []
    hits_at_1 = 0
    hits_at_k = 0

    print(f"\nEvaluating {total_queries} queries (Top-{top_k} Retrieval)...\n")
    print(f"{'#':<3} | {'Query':<36} | {'Target':<10} | {'Top-1 Ret':<10} | {'Found':<5} | {'RR':<5}")
    print("-" * 75)

    for idx, test in enumerate(BENCHMARK_CASES, start=1):
        query = test["query"]
        expected = test["expected_doc_ids"]

        start_time = time.time()
        results = retriever.retrieve(query, top_k=top_k)
        latency = (time.time() - start_time) * 1000

        retrieved_ids = [hit.doc_id for hit in results]
        top_1_id = retrieved_ids[0] if retrieved_ids else "None"

        # Check hits
        hit_rank = 0
        for rank, r_id in enumerate(retrieved_ids, start=1):
            if r_id in expected:
                hit_rank = rank
                break

        rr = (1.0 / hit_rank) if hit_rank > 0 else 0.0
        reciprocal_ranks.append(rr)

        if hit_rank == 1:
            hits_at_1 += 1
        if hit_rank > 0:
            hits_at_k += 1

        short_query = query[:34] + ".." if len(query) > 34 else query
        status = "PASS" if hit_rank > 0 else "FAIL"
        print(f"{idx:<3} | {short_query:<36} | {','.join(expected):<10} | {top_1_id:<10} | {status:<5} | {rr:<5.2f}")

    # Metrics computation
    mrr = sum(reciprocal_ranks) / total_queries
    accuracy_at_1 = (hits_at_1 / total_queries) * 100.0
    recall_at_k = (hits_at_k / total_queries) * 100.0

    print("\n" + "=" * 75)
    print("BENCHMARK EVALUATION RESULTS")
    print("=" * 75)
    print(f"Total Benchmark Queries:   {total_queries}")
    print(f"Top-1 Accuracy:            {accuracy_at_1:.1f}% ({hits_at_1}/{total_queries})")
    print(f"Recall@{top_k}:                   {recall_at_k:.1f}% ({hits_at_k}/{total_queries})")
    print(f"Mean Reciprocal Rank (MRR): {mrr:.4f}")
    print(f"Retrieval Benchmark:       {'ALL TESTS PASSED (100% RECALL)' if recall_at_k == 100 else 'NEEDS TUNING'}")
    print("=" * 75)

    return {
        "status": "success",
        "total_queries": total_queries,
        "mrr": mrr,
        "accuracy_at_1": accuracy_at_1,
        "recall_at_k": recall_at_k
    }


if __name__ == "__main__":
    run_benchmark(top_k=3)
