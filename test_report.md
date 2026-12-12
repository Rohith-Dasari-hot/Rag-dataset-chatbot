# Test Report

- Date: 2026-12-12
- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- LLM: openai/gpt-oss-120b
- Top-k: 3, similarity threshold: 0.35
- Records: 55 used (3 incomplete and 2 duplicate rows removed)

**Retrieval:** the correct record was retrieved for 9 of 9 answerable questions.
**Results:** Pass: 14

| # | Type | Question | Expected answer | Actual answer | Retrieval (top score) | Grounded? | Status |
|---|---|---|---|---|---|---|---|
| 1 | Factual | What courses are available? | The college offers B.Tech, M.Tech, MBA and MCA programmes. | The college offers B.Tech, M.Tech, MBA, and MCA programmes. | Pass (0.67) | Yes | Pass |
| 2 | Factual | What is the admission process? | Students must qualify through the entrance examination, attend counselling and complete the application process with document verification. | Students must qualify through the entrance examination, attend counselling and complete the application process with document verification. | Pass (0.79) | Yes | Pass |
| 3 | Factual | Does the college provide hostel facilities? | Yes, separate hostel facilities are available on campus for boys and girls. | Yes, the college provides separate hostel facilities for boys and girls. | Pass (0.75) | Yes | Pass |
| 4 | Factual | What is the annual tuition fee for B.Tech? | The annual tuition fee for B.Tech is INR 1,20,000. | The annual tuition fee for B.Tech is INR 1,20,000. | Pass (0.70) | Yes | Pass |
| 5 | Factual | What is the admission eligibility for Computer Science? | Applicants must pass 10+2 with Mathematics, Physics and Chemistry with at least 60 percent aggregate and hold a valid entrance examination rank. | Applicants must pass 10+2 with Mathematics, Physics and Chemistry with at least 60 percent aggregate and hold a valid entrance examination rank. | Pass (0.73) | Yes | Pass |
| 6 | Paraphrased | Which programs can students study? | The college offers B.Tech, M.Tech, MBA and MCA programmes. | The college offers B.Tech, M.Tech, MBA, and MCA programmes. | Pass (0.39) | Yes | Pass |
| 7 | Paraphrased | Does the institution help students find jobs? | The college provides placement assistance through its Training and Placement Cell. | Yes, the institution provides placement assistance through its Training and Placement Cell. | Pass (0.43) | Yes | Pass |
| 8 | Paraphrased | Explain the admission procedure. | Students must qualify through the entrance examination, attend counselling and complete the application process with document verification. | Students must qualify through the entrance examination, attend counselling, and complete the application process with document verification. | Pass (0.74) | Yes | Pass |
| 9 | Paraphrased | What facilities does the college offer? | The campus offers a central library, computer laboratories, hostels, a canteen, sports grounds, an auditorium, a medical room and college buses. | The college offers a central library, computer laboratories, hostels, a canteen, sports grounds, an auditorium, a medical room, and college buses. | Pass (0.77) | Yes | Pass |
| 10 | Out of dataset | What is the weather today? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Nothing above threshold (0.14) | Yes | Pass |
| 11 | Out of dataset | Who won the last cricket world cup? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Nothing above threshold (0.16) | Yes | Pass |
| 12 | Out of dataset | Does the college offer international student scholarships? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 3 above threshold (0.45) | Yes | Pass |
| 13 | Out of dataset | What is the hostel fee for international students? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 3 above threshold (0.52) | Yes | Pass |
| 14 | Out of dataset | What is the capital of France? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Nothing above threshold (0.16) | Yes | Pass |

**How to read this:** "Grounded" means every number in the answer appears in the retrieved
records (or the question), or, for out-of-dataset questions, that the exact fallback was returned.
"Review" means an automatic check did not match; read that answer yourself. These checks are
simple, so read all answers before submitting.
