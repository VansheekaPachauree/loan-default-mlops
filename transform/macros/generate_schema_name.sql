{# Use custom schema names verbatim (clean, features) instead of dbt's default
   prefixed naming. Keeps the layers readable: raw -> clean -> features. #}
{% macro generate_schema_name(custom_schema_name, node) -%}
    {%- if custom_schema_name is none -%}
        {{ target.schema }}
    {%- else -%}
        {{ custom_schema_name | trim }}
    {%- endif -%}
{%- endmacro %}
