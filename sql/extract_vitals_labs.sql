-- Reproducible DuckDB SQL Vital Signs & Lab Feature Aggregation
-- Aggregates structured physiological signals strictly within each ICU stay [intime, outtime]
-- to prevent post-discharge data leakage.

WITH vitals AS (
    SELECT
        ce.stay_id,
        -- Heart Rate (220045)
        AVG(CASE WHEN ce.itemid = 220045 AND ce.valuenum BETWEEN 20 AND 250 THEN ce.valuenum END) AS hr_mean,
        MIN(CASE WHEN ce.itemid = 220045 AND ce.valuenum BETWEEN 20 AND 250 THEN ce.valuenum END) AS hr_min,
        MAX(CASE WHEN ce.itemid = 220045 AND ce.valuenum BETWEEN 20 AND 250 THEN ce.valuenum END) AS hr_max,
        ARG_MAX(CASE WHEN ce.itemid = 220045 AND ce.valuenum BETWEEN 20 AND 250 THEN ce.valuenum END, ce.charttime) AS hr_last,

        -- Systolic BP (220179, 220050)
        AVG(CASE WHEN ce.itemid IN (220179, 220050) AND ce.valuenum BETWEEN 30 AND 300 THEN ce.valuenum END) AS sbp_mean,
        MIN(CASE WHEN ce.itemid IN (220179, 220050) AND ce.valuenum BETWEEN 30 AND 300 THEN ce.valuenum END) AS sbp_min,
        ARG_MAX(CASE WHEN ce.itemid IN (220179, 220050) AND ce.valuenum BETWEEN 30 AND 300 THEN ce.valuenum END, ce.charttime) AS sbp_last,

        -- Mean BP (220181, 220052)
        AVG(CASE WHEN ce.itemid IN (220181, 220052) AND ce.valuenum BETWEEN 20 AND 220 THEN ce.valuenum END) AS mbp_mean,
        MIN(CASE WHEN ce.itemid IN (220181, 220052) AND ce.valuenum BETWEEN 20 AND 220 THEN ce.valuenum END) AS mbp_min,

        -- Respiratory Rate (220210, 224690)
        AVG(CASE WHEN ce.itemid IN (220210, 224690) AND ce.valuenum BETWEEN 4 AND 60 THEN ce.valuenum END) AS rr_mean,
        MAX(CASE WHEN ce.itemid IN (220210, 224690) AND ce.valuenum BETWEEN 4 AND 60 THEN ce.valuenum END) AS rr_max,
        ARG_MAX(CASE WHEN ce.itemid IN (220210, 224690) AND ce.valuenum BETWEEN 4 AND 60 THEN ce.valuenum END, ce.charttime) AS rr_last,

        -- SpO2 (220277)
        AVG(CASE WHEN ce.itemid = 220277 AND ce.valuenum BETWEEN 50 AND 100 THEN ce.valuenum END) AS spo2_mean,
        MIN(CASE WHEN ce.itemid = 220277 AND ce.valuenum BETWEEN 50 AND 100 THEN ce.valuenum END) AS spo2_min,
        ARG_MAX(CASE WHEN ce.itemid = 220277 AND ce.valuenum BETWEEN 50 AND 100 THEN ce.valuenum END, ce.charttime) AS spo2_last,

        -- Temperature C (convert F 223761 -> C, or direct C 223762)
        AVG(CASE
            WHEN ce.itemid = 223761 AND ce.valuenum BETWEEN 85 AND 110 THEN (ce.valuenum - 32.0) * 5.0 / 9.0
            WHEN ce.itemid = 223762 AND ce.valuenum BETWEEN 30 AND 44 THEN ce.valuenum
        END) AS temp_c_mean,
        MAX(CASE
            WHEN ce.itemid = 223761 AND ce.valuenum BETWEEN 85 AND 110 THEN (ce.valuenum - 32.0) * 5.0 / 9.0
            WHEN ce.itemid = 223762 AND ce.valuenum BETWEEN 30 AND 44 THEN ce.valuenum
        END) AS temp_c_max
    FROM read_csv_auto('{icu_path}/chartevents.csv.gz') ce
    INNER JOIN cohort c ON ce.stay_id = c.stay_id
    WHERE CAST(ce.charttime AS TIMESTAMP) BETWEEN c.intime AND c.outtime
    GROUP BY ce.stay_id
),
labs AS (
    SELECT
        c.stay_id,
        -- Lactate (50813)
        MAX(CASE WHEN le.itemid = 50813 AND le.valuenum BETWEEN 0.1 AND 30 THEN le.valuenum END) AS lactate_max,
        ARG_MAX(CASE WHEN le.itemid = 50813 AND le.valuenum BETWEEN 0.1 AND 30 THEN le.valuenum END, le.charttime) AS lactate_last,
        -- Creatinine (50912)
        MAX(CASE WHEN le.itemid = 50912 AND le.valuenum BETWEEN 0.1 AND 25 THEN le.valuenum END) AS creatinine_max,
        ARG_MAX(CASE WHEN le.itemid = 50912 AND le.valuenum BETWEEN 0.1 AND 25 THEN le.valuenum END, le.charttime) AS creatinine_last,
        -- WBC (51301, 51300)
        AVG(CASE WHEN le.itemid IN (51301, 51300) AND le.valuenum BETWEEN 0.1 AND 200 THEN le.valuenum END) AS wbc_mean,
        MAX(CASE WHEN le.itemid IN (51301, 51300) AND le.valuenum BETWEEN 0.1 AND 200 THEN le.valuenum END) AS wbc_max,
        -- Hemoglobin (51222)
        MIN(CASE WHEN le.itemid = 51222 AND le.valuenum BETWEEN 2 AND 25 THEN le.valuenum END) AS hemoglobin_min,
        ARG_MAX(CASE WHEN le.itemid = 51222 AND le.valuenum BETWEEN 2 AND 25 THEN le.valuenum END, le.charttime) AS hemoglobin_last,
        -- Platelets (51265)
        MIN(CASE WHEN le.itemid = 51265 AND le.valuenum BETWEEN 5 AND 1500 THEN le.valuenum END) AS platelets_min,
        -- BUN (51006)
        MAX(CASE WHEN le.itemid = 51006 AND le.valuenum BETWEEN 1 AND 250 THEN le.valuenum END) AS bun_max,
        -- Sodium (50983)
        AVG(CASE WHEN le.itemid = 50983 AND le.valuenum BETWEEN 100 AND 180 THEN le.valuenum END) AS sodium_mean,
        -- Potassium (50971)
        MAX(CASE WHEN le.itemid = 50971 AND le.valuenum BETWEEN 1.5 AND 10 THEN le.valuenum END) AS potassium_max,
        -- Glucose (50931, 50809)
        AVG(CASE WHEN le.itemid IN (50931, 50809) AND le.valuenum BETWEEN 20 AND 1200 THEN le.valuenum END) AS glucose_mean,
        -- Bicarbonate (50882)
        MIN(CASE WHEN le.itemid = 50882 AND le.valuenum BETWEEN 5 AND 50 THEN le.valuenum END) AS bicarbonate_min
    FROM read_csv_auto('{hosp_path}/labevents.csv.gz') le
    INNER JOIN cohort c ON le.hadm_id = c.hadm_id
    WHERE CAST(le.charttime AS TIMESTAMP) BETWEEN c.admittime AND c.outtime
    GROUP BY c.stay_id
)
SELECT
    c.*,
    v.hr_mean, v.hr_min, v.hr_max, v.hr_last,
    v.sbp_mean, v.sbp_min, v.sbp_last,
    v.mbp_mean, v.mbp_min,
    v.rr_mean, v.rr_max, v.rr_last,
    v.spo2_mean, v.spo2_min, v.spo2_last,
    v.temp_c_mean, v.temp_c_max,
    l.lactate_max, l.lactate_last,
    l.creatinine_max, l.creatinine_last,
    l.wbc_mean, l.wbc_max,
    l.hemoglobin_min, l.hemoglobin_last,
    l.platelets_min,
    l.bun_max,
    l.sodium_mean,
    l.potassium_max,
    l.glucose_mean,
    l.bicarbonate_min
FROM cohort c
LEFT JOIN vitals v ON c.stay_id = v.stay_id
LEFT JOIN labs l ON c.stay_id = l.stay_id
ORDER BY c.subject_id, c.intime;
