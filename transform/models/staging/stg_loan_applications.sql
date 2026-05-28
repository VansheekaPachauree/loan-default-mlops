{{ config(materialized="view") }}

-- CLEAN layer for the German Credit data.
-- This dataset has no missing values or duplicates, so the work here is DECODING
-- the A-codes into readable labels (using the official codebook) and RESTRUCTURING
-- the one column that jams two facts together (sex + marital status).
-- Numeric columns are already clean and pass straight through.

with raw as (

    select * from {{ source('raw', 'loan_applications') }}

),

decoded as (

    select
        application_id,

        -- numerics pass through (already clean)
        duration_months,
        credit_amount,
        installment_rate,
        residence_since,
        age_years,
        existing_credits,
        num_dependents,

        -- categorical decodes (one CASE per column, straight from the codebook)
        case checking_status
            when 'A11' then 'lt_0_dm'
            when 'A12' then '0_to_200_dm'
            when 'A13' then 'ge_200_dm'
            when 'A14' then 'no_account'
        end as checking_status,

        case credit_history
            when 'A30' then 'none_or_all_paid'
            when 'A31' then 'all_paid_this_bank'
            when 'A32' then 'paid_duly_till_now'
            when 'A33' then 'past_delay'
            when 'A34' then 'critical_other_credits'
        end as credit_history,

        case purpose
            when 'A40' then 'car_new'
            when 'A41' then 'car_used'
            when 'A42' then 'furniture_equipment'
            when 'A43' then 'radio_tv'
            when 'A44' then 'domestic_appliances'
            when 'A45' then 'repairs'
            when 'A46' then 'education'
            when 'A47' then 'vacation'
            when 'A48' then 'retraining'
            when 'A49' then 'business'
            when 'A410' then 'other'
        end as purpose,

        case savings_status
            when 'A61' then 'lt_100_dm'
            when 'A62' then '100_to_500_dm'
            when 'A63' then '500_to_1000_dm'
            when 'A64' then 'ge_1000_dm'
            when 'A65' then 'unknown_or_none'
        end as savings_status,

        case employment_since
            when 'A71' then 'unemployed'
            when 'A72' then 'lt_1_year'
            when 'A73' then '1_to_4_years'
            when 'A74' then '4_to_7_years'
            when 'A75' then 'ge_7_years'
        end as employment_since,

        -- the one structural fix: split sex and marital status apart
        case personal_status_sex
            when 'A91' then 'male'
            when 'A92' then 'female'
            when 'A93' then 'male'
            when 'A94' then 'male'
            when 'A95' then 'female'
        end as sex,

        case personal_status_sex
            when 'A91' then 'divorced_separated'
            when 'A92' then 'divorced_separated_married'
            when 'A93' then 'single'
            when 'A94' then 'married_widowed'
            when 'A95' then 'single'
        end as marital_status,

        case other_debtors
            when 'A101' then 'none'
            when 'A102' then 'co_applicant'
            when 'A103' then 'guarantor'
        end as other_debtors,

        case property_type
            when 'A121' then 'real_estate'
            when 'A122' then 'soc_sav_agree_or_life_insurance'
            when 'A123' then 'car_or_other'
            when 'A124' then 'none_or_unknown'
        end as property_type,

        case other_installment_plans
            when 'A141' then 'bank'
            when 'A142' then 'stores'
            when 'A143' then 'none'
        end as other_installment_plans,

        case housing
            when 'A151' then 'rent'
            when 'A152' then 'own'
            when 'A153' then 'for_free'
        end as housing,

        case job
            when 'A171' then 'unemployed_unskilled_nonresident'
            when 'A172' then 'unskilled_resident'
            when 'A173' then 'skilled'
            when 'A174' then 'management_self_employed'
        end as job,

        case telephone
            when 'A191' then false
            when 'A192' then true
        end as has_telephone,

        case foreign_worker
            when 'A201' then true
            when 'A202' then false
        end as is_foreign_worker,

        -- TARGET: source uses 1 = good, 2 = bad. We model DEFAULT, so the positive
        -- class (1) must mean "bad". This flip is easy to get wrong, so it lives here.
        case when credit_risk = 2 then 1 else 0 end as loan_default

    from raw

)

select * from decoded
