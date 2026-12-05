-- Harmonized DuckDB SQL Cohort & Feature Extraction for eICU-CRD Demo v2.0.1
-- Produces the exact same feature schema as MIMIC-IV (sql/extract_vitals_labs.sql)
-- so eICU stays can augment MIMIC-IV model training without data leakage.

WITH parsed_patient AS (
    SELECT
        patientunitstayid AS stay_id,
        patienthealthsystemstayid AS hadm_id,
        DENSE_RANK() OVER (ORDER BY uniquepid) + 90000000 AS subject_id,
        unittype AS first_careunit,
        unittype AS last_careunit,
        GREATEST(0.0, CAST(unitdischargeoffset AS DOUBLE) / 1440.0) AS icu_los_days,
        GREATEST(
            0.0,
            CAST(hospitaldischargeoffset - hospitaladmitoffset AS DOUBLE) / 1440.0
        ) AS hosp_los_days,
        CASE
            WHEN UPPER(CAST(gender AS VARCHAR)) LIKE 'M%' THEN 'M'
            ELSE 'F'
        END AS gender,
        CASE
            WHEN TRIM(CAST(age AS VARCHAR)) = '> 89' THEN 91
            WHEN TRY_CAST(TRIM(CAST(age AS VARCHAR)) AS INTEGER) IS NOT NULL
                THEN TRY_CAST(TRIM(CAST(age AS VARCHAR)) AS INTEGER)
            ELSE NULL
        END AS age,
        COALESCE(hospitaladmitoffset, 0) AS hospitaladmitoffset,
        COALESCE(unitdischargeoffset, 0) AS unitdischargeoffset,
        unitdischargestatus,
        GREATEST(0, COALESCE(TRY_CAST(unitvisitnumber AS INTEGER), 1) - 1) AS prior_icu_stays,
        LEAD(unitstaytype) OVER (
            PARTITION BY patienthealthsystemstayid
            ORDER BY TRY_CAST(unitvisitnumber AS INTEGER), -COALESCE(hospitaladmitoffset, 0)
        ) AS next_unitstaytype,
        COALESCE(apacheadmissiondx, '') AS apacheadmissiondx,
        COALESCE(hospitaldischargelocation, 'HOME') AS discharge_location
    FROM read_csv_auto('{eicu_path}/patient.csv.gz')
),
cohort AS (
    SELECT
        *,
        CASE WHEN next_unitstaytype = 'readmit' THEN 1 ELSE 0 END AS readmitted_30d
    FROM parsed_patient
    WHERE age IS NOT NULL
      AND age >= 18
      AND unitdischargestatus = 'Alive'
),
diag_summary AS (
    SELECT
        patientunitstayid AS stay_id,
        COUNT(DISTINCT diagnosisstring) AS diagnosis_count
    FROM read_csv_auto('{eicu_path}/diagnosis.csv.gz')
    GROUP BY patientunitstayid
),
vitals AS (
    SELECT
        vp.patientunitstayid AS stay_id,
        AVG(CASE WHEN vp.heartrate BETWEEN 20 AND 250 THEN vp.heartrate END) AS hr_mean,
        MIN(CASE WHEN vp.heartrate BETWEEN 20 AND 250 THEN vp.heartrate END) AS hr_min,
        MAX(CASE WHEN vp.heartrate BETWEEN 20 AND 250 THEN vp.heartrate END) AS hr_max,
        ARG_MAX(CASE WHEN vp.heartrate BETWEEN 20 AND 250 THEN vp.heartrate END, vp.observationoffset) AS hr_last,

        AVG(CASE WHEN vp.systemicsystolic BETWEEN 30 AND 300 THEN vp.systemicsystolic END) AS sbp_mean,
        MIN(CASE WHEN vp.systemicsystolic BETWEEN 30 AND 300 THEN vp.systemicsystolic END) AS sbp_min,
        ARG_MAX(CASE WHEN vp.systemicsystolic BETWEEN 30 AND 300 THEN vp.systemicsystolic END, vp.observationoffset) AS sbp_last,

        AVG(CASE WHEN vp.systemicmean BETWEEN 20 AND 220 THEN vp.systemicmean END) AS mbp_mean,
        MIN(CASE WHEN vp.systemicmean BETWEEN 20 AND 220 THEN vp.systemicmean END) AS mbp_min,

        AVG(CASE WHEN vp.respiration BETWEEN 4 AND 60 THEN vp.respiration END) AS rr_mean,
        MAX(CASE WHEN vp.respiration BETWEEN 4 AND 60 THEN vp.respiration END) AS rr_max,
        ARG_MAX(CASE WHEN vp.respiration BETWEEN 4 AND 60 THEN vp.respiration END, vp.observationoffset) AS rr_last,

        AVG(CASE WHEN vp.sao2 BETWEEN 50 AND 100 THEN vp.sao2 END) AS spo2_mean,
        MIN(CASE WHEN vp.sao2 BETWEEN 50 AND 100 THEN vp.sao2 END) AS spo2_min,
        ARG_MAX(CASE WHEN vp.sao2 BETWEEN 50 AND 100 THEN vp.sao2 END, vp.observationoffset) AS spo2_last,

        AVG(CASE WHEN vp.temperature BETWEEN 30 AND 44 THEN vp.temperature END) AS temp_c_mean,
        MAX(CASE WHEN vp.temperature BETWEEN 30 AND 44 THEN vp.temperature END) AS temp_c_max
    FROM read_csv_auto('{eicu_path}/vitalPeriodic.csv.gz') vp
    INNER JOIN cohort c ON vp.patientunitstayid = c.stay_id
    WHERE vp.observationoffset BETWEEN 0 AND c.unitdischargeoffset
    GROUP BY vp.patientunitstayid
),
labs AS (
    SELECT
        lb.patientunitstayid AS stay_id,
        MAX(CASE WHEN LOWER(lb.labname) = 'lactate' AND lb.labresult BETWEEN 0.1 AND 30 THEN lb.labresult END) AS lactate_max,
        ARG_MAX(CASE WHEN LOWER(lb.labname) = 'lactate' AND lb.labresult BETWEEN 0.1 AND 30 THEN lb.labresult END, lb.labresultoffset) AS lactate_last,

        MAX(CASE WHEN LOWER(lb.labname) = 'creatinine' AND lb.labresult BETWEEN 0.1 AND 25 THEN lb.labresult END) AS creatinine_max,
        ARG_MAX(CASE WHEN LOWER(lb.labname) = 'creatinine' AND lb.labresult BETWEEN 0.1 AND 25 THEN lb.labresult END, lb.labresultoffset) AS creatinine_last,

        AVG(CASE WHEN LOWER(lb.labname) LIKE 'wbc%' AND lb.labresult BETWEEN 0.1 AND 200 THEN lb.labresult END) AS wbc_mean,
        MAX(CASE WHEN LOWER(lb.labname) LIKE 'wbc%' AND lb.labresult BETWEEN 0.1 AND 200 THEN lb.labresult END) AS wbc_max,

        MIN(CASE WHEN LOWER(lb.labname) = 'hgb' AND lb.labresult BETWEEN 2 AND 25 THEN lb.labresult END) AS hemoglobin_min,
        ARG_MAX(CASE WHEN LOWER(lb.labname) = 'hgb' AND lb.labresult BETWEEN 2 AND 25 THEN lb.labresult END, lb.labresultoffset) AS hemoglobin_last,

        MIN(CASE WHEN LOWER(lb.labname) LIKE 'platelets%' AND lb.labresult BETWEEN 5 AND 1500 THEN lb.labresult END) AS platelets_min,
        MAX(CASE WHEN LOWER(lb.labname) = 'bun' AND lb.labresult BETWEEN 1 AND 250 THEN lb.labresult END) AS bun_max,
        AVG(CASE WHEN LOWER(lb.labname) = 'sodium' AND lb.labresult BETWEEN 100 AND 180 THEN lb.labresult END) AS sodium_mean,
        MAX(CASE WHEN LOWER(lb.labname) = 'potassium' AND lb.labresult BETWEEN 1.5 AND 10 THEN lb.labresult END) AS potassium_max,
        AVG(CASE WHEN LOWER(lb.labname) = 'glucose' AND lb.labresult BETWEEN 20 AND 1200 THEN lb.labresult END) AS glucose_mean,
        MIN(CASE WHEN LOWER(lb.labname) IN ('bicarbonate', 'hco3') AND lb.labresult BETWEEN 5 AND 50 THEN lb.labresult END) AS bicarbonate_min
    FROM read_csv_auto('{eicu_path}/lab.csv.gz') lb
    INNER JOIN cohort c ON lb.patientunitstayid = c.stay_id
    WHERE lb.labresultoffset <= c.unitdischargeoffset
    GROUP BY lb.patientunitstayid
)
SELECT
    c.subject_id,
    c.hadm_id,
    c.stay_id,
    c.first_careunit,
    c.last_careunit,
    c.icu_los_days,
    c.gender,
    c.age,
    c.hosp_los_days,
    c.discharge_location,
    c.prior_icu_stays,
    COALESCE(d.diagnosis_count, 0) AS diagnosis_count,
    c.readmitted_30d,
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
    l.bicarbonate_min,
    'eicu-crd-demo' AS source_cohort
FROM cohort c
LEFT JOIN diag_summary d ON c.stay_id = d.stay_id
LEFT JOIN vitals v ON c.stay_id = v.stay_id
LEFT JOIN labs l ON c.stay_id = l.stay_id
ORDER BY c.stay_id;
