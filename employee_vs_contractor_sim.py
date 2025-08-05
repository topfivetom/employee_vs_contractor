#!/usr/bin/env python
# coding: utf-8
"""
Monte Carlo simulation to compare total compensation between employee and contractor roles,
with scenarios for remote work vs. commuting, using 2024 tax and reimbursement values.
Accounts for typical benefits (healthcare, 401k, PTO) for employees, equivalent costs for contractors,
and unpaid commuting time. Includes rare mileage reimbursement for employees.
"""

import pandas as pd
import numpy as np
from scipy.stats import norm
import random

# Constants (2024 values)
STANDARD_DEVIATIONS = 3.29  # For 90% confidence interval
WORK_HOURS_PER_DAY = 8
WORK_DAYS_PER_WEEK = 5
WEEKS_PER_YEAR = 52
MONTHS_PER_YEAR = 12
SELF_EMPLOYMENT_TAX_RATE = 0.153  # Full self-employment tax rate for contractors
EMPLOYEE_FICA_RATE = 0.0765  # Employee portion of FICA (Social Security + Medicare)
PTO_HOURS_RATE = 30  # 1 hour PTO for every 30 hours worked
STANDARD_DEDUCTION = 13850  # Single filer standard deduction (2024)
DEPENDENTS = 2
CHILD_TAX_CREDIT_PER_DEPENDENT = 2000  # 2024 child tax credit
MILEAGE_REIMBURSEMENT_RATE = 0.655  # IRS standard mileage rate (2024)
MILEAGE_REIMBURSEMENT_PROBABILITY = 0.2  # 20% chance of employer offering mileage reimbursement
REMOTE_WORK_PROBABILITY = 0.5  # 50% chance of remote work

# Randomized variable ranges (anonymized)
BASE_PAY_PER_HOUR_RANGE = [20, 40]  # Hourly wage for employees
CONTRACTOR_RATE_PER_HOUR_RANGE = [25, 50]  # Higher for contractors due to no benefits
HEALTHCARE_PER_MONTH_RANGE = [300, 600]  # Employee contribution or contractor cost
PTO_DAYS_RANGE = [10, 20]  # Paid time off for employees
RETIREMENT_MATCH_RATE_RANGE = [0.03, 0.06]  # 401k matching for employees
CAR_INSURANCE_PER_MONTH_RANGE = [50, 100]
MILES_DRIVEN_PER_DAY_RANGE = [20, 60]
MILES_PER_GALLON_RANGE = [20, 30]
GAS_DOLLARS_PER_GALLON_RANGE = [2.5, 4.0]
CAR_MAINTENANCE_PER_YEAR_RANGE = [500, 2000]
COMMUTING_HOURS_PER_DAY_RANGE = [0.5, 1.5]

def rand_var(interval):
    """Generate a random variable from a normal distribution within the given interval."""
    mean = np.mean(interval)
    std_dev = (max(interval) - min(interval)) / STANDARD_DEVIATIONS
    return norm.ppf(random.random(), mean, std_dev)

def calculate_work_hours():
    """Calculate work hours and days per various time periods."""
    work_hours_per_week = WORK_HOURS_PER_DAY * WORK_DAYS_PER_WEEK
    work_hours_per_year = work_hours_per_week * WEEKS_PER_YEAR
    work_hours_per_month = work_hours_per_year / MONTHS_PER_YEAR
    work_days_per_year = WORK_DAYS_PER_WEEK * WEEKS_PER_YEAR
    return {
        'work_hours_per_week': work_hours_per_week,
        'work_hours_per_year': work_hours_per_year,
        'work_hours_per_month': work_hours_per_month,
        'work_days_per_year': work_days_per_year
    }

def calculate_employee_benefits(work_hours):
    """Calculate employee-specific benefits."""
    base_pay_per_hour = round(rand_var(BASE_PAY_PER_HOUR_RANGE), 2)
    income_per_year = base_pay_per_hour * work_hours['work_hours_per_year']
    
    healthcare_per_month = round(rand_var(HEALTHCARE_PER_MONTH_RANGE), 0)
    healthcare_per_year = healthcare_per_month * MONTHS_PER_YEAR
    
    pto_days = round(rand_var(PTO_DAYS_RANGE), 0)
    pto_adj = pto_days * WORK_HOURS_PER_DAY * base_pay_per_hour
    
    retirement_match_rate = round(rand_var(RETIREMENT_MATCH_RATE_RANGE), 3)
    retirement_adj = income_per_year * retirement_match_rate
    
    fica_tax = income_per_year * EMPLOYEE_FICA_RATE
    
    return {
        'base_pay_per_hour': base_pay_per_hour,
        'income_per_year': income_per_year,
        'healthcare_per_month': healthcare_per_month,
        'healthcare_per_year': healthcare_per_year,
        'pto_days': pto_days,
        'pto_adj': pto_adj,
        'retirement_match_rate': retirement_match_rate,
        'retirement_adj': retirement_adj,
        'fica_tax': fica_tax
    }

def calculate_contractor_costs(work_hours):
    """Calculate contractor-specific costs and income."""
    contractor_rate_per_hour = round(rand_var(CONTRACTOR_RATE_PER_HOUR_RANGE), 2)
    income_per_year = contractor_rate_per_hour * work_hours['work_hours_per_year']
    
    healthcare_per_month = round(rand_var(HEALTHCARE_PER_MONTH_RANGE), 0)
    healthcare_per_year = healthcare_per_month * MONTHS_PER_YEAR
    
    self_employment_tax = income_per_year * SELF_EMPLOYMENT_TAX_RATE
    se_deductible = self_employment_tax * 0.5
    
    return {
        'contractor_rate_per_hour': contractor_rate_per_hour,
        'income_per_year': income_per_year,
        'healthcare_per_month': healthcare_per_month,
        'healthcare_per_year': healthcare_per_year,
        'self_employment_tax': self_employment_tax,
        'se_deductible': se_deductible
    }

def calculate_commuting_costs(work_hours, base_pay_per_hour, is_employee=False):
    """Calculate commuting costs, including unpaid time and mileage (with reimbursement for employees)."""
    is_remote = random.random() < REMOTE_WORK_PROBABILITY
    if is_remote:
        return {
            'commuting_hours_per_day': 0,
            'commuting_cost': 0,
            'car_maintenance_per_year': 0,
            'miles_driven_per_day': 0,
            'miles_per_gallon': 0,
            'gas_dollars_per_gallon': 0,
            'car_insurance_per_month': 0,
            'car_insurance_per_year': 0,
            'mileage_reimbursement': 0,
            'is_remote': True
        }
    
    commuting_hours_per_day = round(rand_var(COMMUTING_HOURS_PER_DAY_RANGE), 2)
    commuting_hours_per_year = commuting_hours_per_day * work_hours['work_days_per_year']
    commuting_cost = commuting_hours_per_year * base_pay_per_hour  # Unpaid time cost
    
    car_maintenance_per_year = round(rand_var(CAR_MAINTENANCE_PER_YEAR_RANGE), 0)
    miles_driven_per_day = round(rand_var(MILES_DRIVEN_PER_DAY_RANGE), 0)
    miles_per_gallon = round(rand_var(MILES_PER_GALLON_RANGE), 2)
    gas_dollars_per_gallon = round(rand_var(GAS_DOLLARS_PER_GALLON_RANGE), 2)
    
    gas_dollars_per_mile = gas_dollars_per_gallon / miles_per_gallon
    gas_dollars_per_day = gas_dollars_per_mile * miles_driven_per_day
    gas_dollars_per_year = gas_dollars_per_day * work_hours['work_days_per_year']
    
    car_insurance_per_month = round(rand_var(CAR_INSURANCE_PER_MONTH_RANGE), 2)
    car_insurance_per_year = car_insurance_per_month * MONTHS_PER_YEAR
    
    mileage_reimbursement = 0
    if is_employee and random.random() < MILEAGE_REIMBURSEMENT_PROBABILITY:
        mileage_reimbursement = miles_driven_per_day * work_hours['work_days_per_year'] * MILEAGE_REIMBURSEMENT_RATE
    
    return {
        'commuting_hours_per_day': commuting_hours_per_day,
        'commuting_cost': commuting_cost,
        'car_maintenance_per_year': car_maintenance_per_year,
        'miles_driven_per_day': miles_driven_per_day,
        'miles_per_gallon': miles_per_gallon,
        'gas_dollars_per_gallon': gas_dollars_per_gallon,
        'car_insurance_per_month': car_insurance_per_month,
        'car_insurance_per_year': car_insurance_per_year,
        'mileage_reimbursement': mileage_reimbursement,
        'is_remote': False
    }

def calculate_tax_return(income, expenses, is_contractor=False):
    """Calculate tax return with simplified 2024 tax model."""
    taxable_income = max(0, income - expenses - STANDARD_DEDUCTION)
    
    # 2024 tax brackets for single filers
    if taxable_income <= 11000:
        tax = taxable_income * 0.10
    elif taxable_income <= 44725:
        tax = 1100 + (taxable_income - 11000) * 0.12
    elif taxable_income <= 95375:
        tax = 5147 + (taxable_income - 44725) * 0.22
    else:
        tax = 16290 + (taxable_income - 95375) * 0.24
    
    child_tax_credit = min(DEPENDENTS * CHILD_TAX_CREDIT_PER_DEPENDENT, tax)
    total_tax = tax + (income * (SELF_EMPLOYMENT_TAX_RATE if is_contractor else EMPLOYEE_FICA_RATE))
    total_credits = child_tax_credit
    
    return max(0, total_credits - total_tax)

def run_simulation():
    """Run a single Monte Carlo simulation iteration for both roles, comparing remote vs. commuting."""
    work_hours = calculate_work_hours()
    
    # Employee calculations
    emp_benefits = calculate_employee_benefits(work_hours)
    emp_commuting = calculate_commuting_costs(work_hours, emp_benefits['base_pay_per_hour'], is_employee=True)
    
    emp_pos_adjustments = [
        emp_benefits['pto_adj'],
        emp_benefits['retirement_adj'],
        emp_commuting['mileage_reimbursement']
    ]
    emp_neg_adjustments = [
        emp_benefits['healthcare_per_year'],
        emp_benefits['fica_tax'],
        emp_commuting['commuting_cost'],
        emp_commuting['car_insurance_per_year'],
        emp_commuting['car_maintenance_per_year']
    ]
    
    emp_adjusted_income_per_year = emp_benefits['income_per_year'] + sum(emp_pos_adjustments) - sum(emp_neg_adjustments)
    emp_tax_return = calculate_tax_return(emp_adjusted_income_per_year, sum(emp_neg_adjustments), False)
    
    # Contractor calculations
    con_benefits = calculate_contractor_costs(work_hours)
    con_commuting = calculate_commuting_costs(work_hours, con_benefits['contractor_rate_per_hour'], is_employee=False)
    
    con_pos_adjustments = []
    con_neg_adjustments = [
        con_benefits['healthcare_per_year'],
        con_benefits['self_employment_tax'],
        con_commuting['commuting_cost'],
        con_commuting['car_insurance_per_year'],
        con_commuting['car_maintenance_per_year']
    ]
    
    con_adjusted_income_per_year = con_benefits['income_per_year'] + sum(con_pos_adjustments) - sum(con_neg_adjustments)
    con_tax_return = calculate_tax_return(con_adjusted_income_per_year, sum(con_neg_adjustments) + con_benefits['se_deductible'], True)
    
    return {
        'emp_base_pay_per_hour': emp_benefits['base_pay_per_hour'],
        'emp_adjusted_income_per_year': emp_adjusted_income_per_year,
        'emp_adjusted_income_per_hour': emp_adjusted_income_per_year / work_hours['work_hours_per_year'],
        'emp_tax_return': emp_tax_return,
        'emp_net_income_per_year': emp_adjusted_income_per_year + emp_tax_return,
        'emp_net_income_per_hour': (emp_adjusted_income_per_year + emp_tax_return) / work_hours['work_hours_per_year'],
        'emp_healthcare_per_month': emp_benefits['healthcare_per_month'],
        'emp_pto_days': emp_benefits['pto_days'],
        'emp_retirement_match_rate': emp_benefits['retirement_match_rate'],
        'emp_is_remote': emp_commuting['is_remote'],
        'con_rate_per_hour': con_benefits['contractor_rate_per_hour'],
        'con_adjusted_income_per_year': con_adjusted_income_per_year,
        'con_adjusted_income_per_hour': con_adjusted_income_per_year / work_hours['work_hours_per_year'],
        'con_tax_return': con_tax_return,
        'con_net_income_per_year': con_adjusted_income_per_year + con_tax_return,
        'con_net_income_per_hour': (con_adjusted_income_per_year + con_tax_return) / work_hours['work_hours_per_year'],
        'con_healthcare_per_month': con_benefits['healthcare_per_month'],
        'con_is_remote': con_commuting['is_remote'],
        'commuting_hours_per_day': emp_commuting['commuting_hours_per_day'],
        'car_maintenance_per_year': emp_commuting['car_maintenance_per_year'],
        'miles_driven_per_day': emp_commuting['miles_driven_per_day'],
        'miles_per_gallon': emp_commuting['miles_per_gallon'],
        'gas_dollars_per_gallon': emp_commuting['gas_dollars_per_gallon'],
        'car_insurance_per_month': emp_commuting['car_insurance_per_month'],
        'emp_mileage_reimbursement': emp_commuting['mileage_reimbursement']
    }

def main():
    """Run the Monte Carlo simulation and generate results with 2024 values."""
    n_simulations = 1000
    df = pd.concat([pd.DataFrame([run_simulation()]) for _ in range(n_simulations)])
    df = df.sort_values(by=['emp_net_income_per_year'], ascending=False).iloc[10:-10]
    
    # Summary statistics for remote vs. commuting
    emp_remote = df[df['emp_is_remote'] == True][['emp_net_income_per_hour']]
    emp_commuting = df[df['emp_is_remote'] == False][['emp_net_income_per_hour']]
    con_remote = df[df['con_is_remote'] == True][['con_net_income_per_hour']]
    con_commuting = df[df['con_is_remote'] == False][['con_net_income_per_hour']]
    
    summary = pd.DataFrame({
        'Employee (Remote)': emp_remote['emp_net_income_per_hour'].describe(),
        'Employee (Commuting)': emp_commuting['emp_net_income_per_hour'].describe(),
        'Contractor (Remote)': con_remote['con_net_income_per_hour'].describe(),
        'Contractor (Commuting)': con_commuting['con_net_income_per_hour'].describe()
    })
    print("Summary Statistics (2024 Values):")
    print(summary)
    
    # Create histograms for comparison
    df[['emp_net_income_per_hour', 'con_net_income_per_hour']].hist(bins=120)
    
    # Create a chart to visualize the comparison
    chart_data = {
        'labels': ['Employee (Remote)', 'Employee (Commuting)', 'Contractor (Remote)', 'Contractor (Commuting)'],
        'datasets': [{
            'label': 'Mean Net Income per Hour',
            'data': [
                emp_remote['emp_net_income_per_hour'].mean(),
                emp_commuting['emp_net_income_per_hour'].mean(),
                con_remote['con_net_income_per_hour'].mean(),
                con_commuting['con_net_income_per_hour'].mean()
            ],
            'backgroundColor': ['#36A2EB', '#FF6384', '#4BC0C0', '#FFCE56'],
            'borderColor': ['#2A8CBF', '#D94F70', '#3DA8A8', '#E6B800'],
            'borderWidth': 1
        }]
    }
    
    ```chartjs
    {
        "type": "bar",
        "data": {
            "labels": ["Employee (Remote)", "Employee (Commuting)", "Contractor (Remote)", "Contractor (Commuting)"],
            "datasets": [{
                "label": "Mean Net Income per Hour (2024)",
                "data": [
                    chart_data['datasets'][0]['data'][0],
                    chart_data['datasets'][0]['data'][1],
                    chart_data['datasets'][0]['data'][2],
                    chart_data['datasets'][0]['data'][3]
                ],
                "backgroundColor": ["#36A2EB", "#FF6384", "#4BC0C0", "#FFCE56"],
                "borderColor": ["#2A8CBF", "#D94F70", "#3DA8A8", "#E6B800"],
                "borderWidth": 1
            }]
        },
        "options": {
            "scales": {
                "y": {
                    "beginAtZero": true,
                    "title": {
                        "display": true,
                        "text": "Net Income per Hour ($)"
                    }
                },
                "x": {
                    "title": {
                        "display": true,
                        "text": "Work Arrangement"
                    }
                }
            },
            "plugins": {
                "legend": {
                    "display": true
                },
                "title": {
                    "display": true,
                    "text": "Employee vs. Contractor Net Income Comparison (2024)"
                }
            }
        }
    }
    ```
    
    return df, summary

if __name__ == "__main__":
    df, summary = main()