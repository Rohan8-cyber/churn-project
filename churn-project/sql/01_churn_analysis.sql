-- name: overall_churn
SELECT COUNT(*) AS customers,
       SUM(churn = 'Yes') AS churned,
       ROUND(100.0 * SUM(churn = 'Yes') / COUNT(*), 1) AS churn_pct,
       ROUND(SUM(monthlycharges), 0) AS monthly_revenue
FROM customers;

-- name: churn_by_contract
SELECT contract,
       COUNT(*) AS customers,
       ROUND(100.0 * SUM(churn = 'Yes') / COUNT(*), 1) AS churn_pct,
       ROUND(AVG(monthlycharges), 2) AS avg_monthly
FROM customers
GROUP BY contract
ORDER BY churn_pct DESC;

-- name: churn_by_tenure_bucket
SELECT CASE WHEN tenure < 12 THEN '1) 0-11'
            WHEN tenure < 24 THEN '2) 12-23'
            WHEN tenure < 48 THEN '3) 24-47'
            ELSE '4) 48+' END AS tenure_bucket,
       COUNT(*) AS customers,
       ROUND(100.0 * SUM(churn = 'Yes') / COUNT(*), 1) AS churn_pct
FROM customers
GROUP BY 1
ORDER BY 1;

-- name: churn_by_monthly_charge_band
SELECT CASE WHEN monthlycharges < 35 THEN '1) < $35'
            WHEN monthlycharges < 70 THEN '2) $35-70'
            WHEN monthlycharges < 90 THEN '3) $70-90'
            ELSE '4) $90+' END AS charge_band,
       COUNT(*) AS customers,
       ROUND(100.0 * SUM(churn = 'Yes') / COUNT(*), 1) AS churn_pct
FROM customers
GROUP BY 1
ORDER BY 1;

-- name: churn_by_internet_and_support
SELECT internetservice, techsupport,
       COUNT(*) AS customers,
       ROUND(100.0 * SUM(churn = 'Yes') / COUNT(*), 1) AS churn_pct
FROM customers
WHERE internetservice <> 'No'
GROUP BY 1, 2
ORDER BY churn_pct DESC;

-- name: churn_by_payment_method
SELECT paymentmethod,
       COUNT(*) AS customers,
       ROUND(100.0 * SUM(churn = 'Yes') / COUNT(*), 1) AS churn_pct
FROM customers
GROUP BY 1
ORDER BY churn_pct DESC;

-- name: riskiest_segment_share_of_churn
-- Window function: how much of all churn comes from each contract x internet segment?
SELECT contract, internetservice,
       COUNT(*) AS customers,
       SUM(churn = 'Yes') AS churned,
       ROUND(100.0 * SUM(churn = 'Yes') / SUM(SUM(churn = 'Yes')) OVER (), 1) AS pct_of_all_churn
FROM customers
GROUP BY 1, 2
ORDER BY churned DESC;

-- name: revenue_lost_to_churn
SELECT contract,
       ROUND(SUM(CASE WHEN churn = 'Yes' THEN monthlycharges END), 0) AS monthly_revenue_lost,
       ROUND(12 * SUM(CASE WHEN churn = 'Yes' THEN monthlycharges END), 0) AS annualised_revenue_lost
FROM customers
GROUP BY contract
ORDER BY monthly_revenue_lost DESC;
