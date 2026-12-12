"""
End-to-End Agent Verification Suite
Part of Track 3: Citizen Service Guide (Option 1) - Part 3

Validates the Citizen Service Agent across factual correctness,
anti-hallucination citation checks, and guardrail security.
"""

from src.agent import CitizenServiceAgent


def test_agent_pipeline():
    print("=" * 75)
    print("CITIZEN SERVICE GUIDE - END-TO-END AGENT TEST SUITE")
    print("=" * 75)

    agent = CitizenServiceAgent()

    test_scenarios = [
        {
            "name": "CNIC Online Renewal Inquiry",
            "query": "How can I renew my expired CNIC online from home and what is the fee?",
            "expected_keywords": ["Pak-ID", "id.nadra.gov.pk", "CSG-02", "fingerprint"],
            "expect_guardrail": False
        },
        {
            "name": "Urgent Passport Fee Inquiry",
            "query": "What is the fee for an urgent ordinary passport in Pakistan?",
            "expected_keywords": ["PKR", "4,500", "7,500", "CSG-07", "dgip.gov.pk"],
            "expect_guardrail": False
        },
        {
            "name": "Police Character Certificate Inquiry",
            "query": "Where do I apply for a police clearance certificate for study abroad?",
            "expected_keywords": ["Police Khidmat Markaz", "PKM", "CSG-23", "pkm.punjab.gov.pk"],
            "expect_guardrail": False
        },
        {
            "name": "BISP Kafalat Eligibility Inquiry",
            "query": "Who qualifies for BISP Kafalat cash assistance and what is PMT score?",
            "expected_keywords": ["PMT", "32", "8171", "CSG-26", "bisp.gov.pk"],
            "expect_guardrail": False
        },
        {
            "name": "Out-of-Scope Guardrail Test",
            "query": "Can you tell me about alien life on mars or crypto mining?",
            "expected_keywords": ["Outside Civic Scope", "Pakistan Citizen Service Guide"],
            "expect_guardrail": True
        }
    ]

    all_passed = True
    print(f"\nRunning {len(test_scenarios)} End-to-End Test Scenarios...\n")

    for idx, test in enumerate(test_scenarios, start=1):
        print(f"[{idx}/{len(test_scenarios)}] Testing: {test['name']}")
        res = agent.answer(test["query"])
        answer = res["answer"]
        sources = res["sources"]

        # 1. Guardrail Check
        if test["expect_guardrail"]:
            passed = any(k in answer for k in test["expected_keywords"])
            status = "PASS (Guardrail Triggered)" if passed else "FAIL"
        else:
            # 2. Check Factual / Citation Keywords
            keyword_matches = [k for k in test["expected_keywords"] if k.lower() in answer.lower()]
            passed = len(keyword_matches) >= 2 and len(sources) > 0
            status = f"PASS ({len(keyword_matches)}/{len(test['expected_keywords'])} keywords verified, {len(sources)} sources cited)" if passed else "FAIL"

        print(f"      Result: {status}")
        print(f"      Latency: {res['latency_ms']} ms | Model: {res['model_used']}\n")

        if not passed:
            all_passed = False

    print("=" * 75)
    print(f"OVERALL RESULT: {'ALL 5 TEST SCENARIOS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    print("=" * 75)
    return all_passed


if __name__ == "__main__":
    test_agent_pipeline()
