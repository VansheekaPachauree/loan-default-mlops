{{ config(materialized="table") }}

-- FEATURES layer: the model-ready table, one row per application.
-- Carries the clean columns through and adds a couple of derived signals.
-- Categoricals stay as readable strings; turning them into numbers happens at
-- training time, so every feature DEFINITION lives here in one inspectable place.

with clean as (

    select * from {{ ref('stg_loan_applications') }}

),

featured as (

    select
        application_id,

        -- numerics (already model-usable)
        duration_months,
        credit_amount,
        installment_rate,
        residence_since,
        age_years,
        existing_credits,
        num_dependents,

        -- derived: average monthly credit burden. This dataset has no income column,
        -- so this is our best available affordability proxy.
        round(credit_amount * 1.0 / nullif(duration_months, 0), 2) as credit_per_month,

        -- derived: age grouped into bands (a useful signal, and it supports the
        -- fairness analysis later since age is a protected characteristic).
        case
            when age_years < 25 then 'under_25'
            when age_years < 35 then '25_34'
            when age_years < 45 then '35_44'
            when age_years < 60 then '45_59'
            else '60_plus'
        end as age_band,

        -- categoricals carried through (encoded at training time)
        checking_status,
        credit_history,
        purpose,
        savings_status,
        employment_since,
        sex,
        marital_status,
        other_debtors,
        property_type,
        other_installment_plans,
        housing,
        job,
        has_telephone,
        is_foreign_worker,

        -- target
        loan_default

    from clean

)

select * from featured
