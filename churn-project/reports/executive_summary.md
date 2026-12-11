# Customer Churn: Executive Summary

**Audience:** VP Customer Experience, Head of Retention  |  **Data:** 7,043 subscribers (IBM Telco sample)

## The problem
**26.5% of customers (1,869) have churned, taking about $1.67M in annualised recurring revenue** ($139K/month) with them. Retention budget is limited, so the question is *who to call first, and with what offer*.

## What we found
1. **One segment drives most of the churn.** Month-to-month customers on fiber optic are **30% of the base but 62% of all churn**; 55% of them leave.
2. **Contract type is the strongest lever.** Month-to-month customers churn at 42.7% vs 11.3% (one-year) and 2.8% (two-year).
3. **The first year is the danger zone.** Customers with under 12 months' tenure churn at 48%, versus under 10% after four years.
4. **Support and security add-ons are protective.** Fiber customers without tech support churn at 49%; with it, 23%. Electronic-check payers churn at 45% vs about 15-19% for other payment methods.
5. Gender has no effect (26.9% vs 26.2%) and is excluded from the model.

## The prediction model
An XGBoost model (selected by cross-validation among logistic regression, random forest and XGBoost) scores every customer. On a 1,409-customer hold-out set it reaches **ROC-AUC 0.85, recall 75%, precision 55%**. The four models performed within noise of each other, so the result is robust to model choice. SHAP explains each score (contract, tenure, fiber and missing security are the top drivers). Probabilities are calibrated: in the **High-risk tier (21% of customers) 66% actually churned, versus 8% in the Low tier.**

Contacting the High-risk tier reaches **53% of all future churners** with 21% of the outreach, **2.5x better than random targeting** (988 vs about 394 churners reached).

## Recommended actions
| Priority | Action | Target |
|---|---|---|
| 1 | Offer a discounted 12-24 month contract | Month-to-month fiber customers in the High tier (about 1,240 customers) |
| 2 | Free 3-month Online Security / Tech Support trial | Internet customers without either add-on |
| 3 | Onboarding call and first-year loyalty perk | Customers under 12 months' tenure |
| 4 | Bill credit for switching to automatic payment | Electronic-check payers |
| 5 | Proactive network-quality check | Fiber customers in the High tier |

Account managers get a plain-English recommendation per customer (Claude API, grounded in that customer's SHAP drivers) and can query the data in natural language through the dashboard.

## Estimated impact (scenario, not a measured result)
Expected annual revenue lost from the High-risk tier is **$925K**. Assuming a retention offer keeps **25%** of would-be churners at **$50** per contacted customer (1,485 customers):

> Revenue protected **$231K** - program cost **$74K** = **net benefit about $157K per year**

| Net benefit | Cost $25 | Cost $50 | Cost $100 |
|---|---|---|---|
| Success 15% | $102K | $64K | -$10K |
| Success 25% | $194K | $157K | $83K |
| Success 35% | $286K | $249K | $175K |

The program stays profitable in almost every scenario; it breaks even only if offers are expensive *and* weakly effective.

## Caveats and next step
- The success rate and offer cost are **assumptions**; the real values must be measured. **Run an A/B test**: contact a random half of the High-risk tier and compare churn.
- The data is a public sample snapshot; production use needs monthly re-scoring and drift monitoring.
- Scores show who is *likely* to leave, not that an offer will *cause* them to stay. Uplift modelling is the natural next step.
