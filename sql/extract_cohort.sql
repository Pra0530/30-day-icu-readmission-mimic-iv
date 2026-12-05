-- Reproducible DuckDB SQL Cohort Extraction for MIMIC-IV
-- Extracts adult ICU stays, prior utilization, comorbidity burden,
-- and 30-day ICU/hospital readmission labels (excluding in-hospital deaths).

WITH base_stays AS (
    SELECT
        icu.subject_id,
        icu.hadm_id,
        icu.stay_id,
        icu.first_careunit,
        icu.last_careunit,
        CAST(icu.intime AS TIMESTAMP) AS intime,
        CAST(icu.outtime AS TIMESTAMP) AS outtime,
        CAST(icu.los AS DOUBLE) AS icu_los_days,
        pat.gender,
        CAST(pat.anchor_age AS INTEGER) AS age,
        CAST(adm.admittime AS TIMESTAMP) AS admittime,
        CAST(adm.dischtime AS TIMESTAMP) AS dischtime,
        adm.admission_type,
        adm.admission_location,
        adm.discharge_location,
        adm.insurance,
        adm.race,
        CAST(adm.hospital_expire_flag AS INTEGER) AS hospital_expire_flag,
        LEAD(CAST(icu.intime AS TIMESTAMP)) OVER (
            PARTITION BY icu.subject_id ORDER BY CAST(icu.intime AS TIMESTAMP)
        ) AS next_icu_intime,
        LEAD(CAST(adm.admittime AS TIMESTAMP)) OVER (
            PARTITION BY icu.subject_id ORDER BY CAST(icu.intime AS TIMESTAMP)
        ) AS next_hadm_admittime,
        COUNT(*) OVER (
            PARTITION BY icu.subject_id
            ORDER BY CAST(icu.intime AS TIMESTAMP)
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_icu_stays
    FROM read_csv_auto('{icu_path}/icustays.csv.gz') icu
    INNER JOIN read_csv_auto('{hosp_path}/patients.csv.gz') pat
        ON icu.subject_id = pat.subject_id
    INNER JOIN read_csv_auto('{hosp_path}/admissions.csv.gz') adm
        ON icu.hadm_id = adm.hadm_id
    WHERE CAST(pat.anchor_age AS INTEGER) >= 18
      AND icu.outtime IS NOT NULL
),
diag_summary AS (
    SELECT
        hadm_id,
        COUNT(DISTINCT icd_code) AS diagnosis_count,
        STRING_AGG(DISTINCT icd_code, ',') AS icd_codes
    FROM read_csv_auto('{hosp_path}/diagnoses_icd.csv.gz')
    GROUP BY hadm_id
)
SELECT
    b.subject_id,
    b.hadm_id,
    b.stay_id,
    b.first_careunit,
    b.last_careunit,
    b.intime,
    b.outtime,
    b.icu_los_days,
    b.gender,
    b.age,
    b.admittime,
    b.dischtime,
    EPOCH(b.dischtime - b.admittime) / 86400.0 AS hosp_los_days,
    b.admission_type,
    b.admission_location,
    b.discharge_location,
    b.insurance,
    b.race,
    b.hospital_expire_flag,
    COALESCE(b.prior_icu_stays, 0) AS prior_icu_stays,
    COALESCE(d.diagnosis_count, 0) AS diagnosis_count,
    COALESCE(d.icd_codes, '') AS icd_codes,
    CASE
        WHEN b.next_icu_intime IS NOT NULL
         AND b.next_icu_intime > b.outtime
         AND b.next_icu_intime <= b.outtime + INTERVAL '30 days'
        THEN 1
        WHEN b.next_hadm_admittime IS NOT NULL
         AND b.next_hadm_admittime > b.dischtime
         AND b.next_hadm_admittime <= b.dischtime + INTERVAL '30 days'
        THEN 1
        ELSE 0
    END AS readmitted_30d
FROM base_stays b
LEFT JOIN diag_summary d
    ON b.hadm_id = d.hadm_id
WHERE b.hospital_expire_flag = 0
ORDER BY b.subject_id, b.intime;
