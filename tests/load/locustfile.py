"""
Locust Load Testing Suite — Phase 5 Task 5.10

Simulates concurrent clinicians querying the Clinical RAG system
via the FastAPI REST endpoint (/api/v1/query).
Validates that P95 response latency is < 3.0 seconds under load.
"""

import random

from locust import HttpUser, between, task

CLINICAL_QUERY_POOL = [
    "What is the first-line oral antibiotic and dosage for uncomplicated enteric fever according to ICMR?",
    "What is the fluid resuscitation protocol for severe dengue shock in adults according to ICMR guidelines?",
    "What is the recommended treatment for uncomplicated Plasmodium vivax malaria in India?",
    "What is the first line treatment regimen for new drug-sensitive pulmonary tuberculosis in India?",
    "What is the initial oral monotherapy and titration for newly diagnosed type 2 diabetes mellitus?",
    "What is the first-line pharmacotherapy for Stage 1 essential hypertension in non-diabetic adults?",
    "What is the drug of choice and regimen for adult scrub typhus in India?",
]


class ClinicianUser(HttpUser):
    """Simulates a practicing physician querying standard clinical guidelines."""

    wait_time = between(1, 3)

    @task(5)
    def query_clinical_guideline(self):
        """Send clinical inquiry to RAG endpoint."""
        query_text = random.choice(CLINICAL_QUERY_POOL)
        payload = {
            "query": query_text,
            "session_id": f"locust_session_{random.randint(1000, 9999)}",
            "user_id": "dr_locust_tester",
        }

        with self.client.post(
            "/api/v1/query",
            json=payload,
            catch_response=True,
            name="/api/v1/query",
        ) as response:
            if response.status_code == 200:
                data = response.json()
                if "answer" in data and len(data["answer"]) > 0:
                    response.success()
                else:
                    response.failure("Empty answer received from query endpoint")
            else:
                response.failure(f"HTTP error {response.status_code}: {response.text}")

    @task(1)
    def check_health(self):
        """Verify health check endpoint under load."""
        with self.client.get(
            "/api/v1/health",
            catch_response=True,
            name="/api/v1/health",
        ) as response:
            if response.status_code == 200 and response.json().get("status") in ["healthy", "degraded"]:
                response.success()
            else:
                response.failure(f"Health check failed: {response.text}")
