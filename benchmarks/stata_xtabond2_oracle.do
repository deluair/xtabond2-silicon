* Reproducible StataNow SE 19.5 Oracle & Timing Script for xtabond2-silicon.
* Run in a directory containing abdata.dta and nlswork.dta:
*   stata-se -b do stata_xtabond2_oracle.do
set more off
set linesize 255

* ==================== 1. Arellano & Bond (1991) abdata ====================
use abdata.dta, clear
xtset id year

* 1a) Diff GMM 1-step robust (all lags)
quietly xtabond n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) noconstant vce(robust)
display "ORACLE|abdata|diff_all|step1|N=" e(N) "|Ng=" e(N_g) "|L=" e(zrank)
matrix b = e(b)
matrix V = e(V)
forvalues j = 1/16 {
    display "ORACLE|abdata|diff_all|B1_" (`j'-1) "=" %23.16e b[1,`j']
    display "ORACLE|abdata|diff_all|SE1_" (`j'-1) "=" %23.16e sqrt(V[`j',`j'])
}
estat abond
matrix A = r(arm)
display "ORACLE|abdata|diff_all|AR1_1=" %23.16e A[1,2]
display "ORACLE|abdata|diff_all|AR2_1=" %23.16e A[2,2]

* 1b) Diff GMM 2-step Windmeijer WC-robust (all lags) + timing
timer clear 1
forvalues r = 1/5 {
    timer on 1
    quietly xtabond n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) noconstant twostep vce(robust)
    timer off 1
}
quietly timer list 1
display "TIMER|abdata|diff_all|ms=" %12.4f (1000.0 * r(t1) / 5.0)
matrix b = e(b)
matrix V = e(V)
forvalues j = 1/16 {
    display "ORACLE|abdata|diff_all|B2_" (`j'-1) "=" %23.16e b[1,`j']
    display "ORACLE|abdata|diff_all|SE2_WC_" (`j'-1) "=" %23.16e sqrt(V[`j',`j'])
}
estat abond
matrix A = r(arm)
display "ORACLE|abdata|diff_all|AR1_2=" %23.16e A[1,2]
display "ORACLE|abdata|diff_all|AR2_2=" %23.16e A[2,2]

* 1c) Diff GMM 2-step uncorrected SEs + Hansen J (Stata calls 2-step J "Sargan")
quietly xtabond n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) noconstant twostep
matrix V = e(V)
forvalues j = 1/16 {
    display "ORACLE|abdata|diff_all|SE2_UNC_" (`j'-1) "=" %23.16e sqrt(V[`j',`j'])
}
estat sargan
display "ORACLE|abdata|diff_all|HANSEN_J=" %23.16e e(sargan)
display "ORACLE|abdata|diff_all|DF=" (e(zrank) - e(df_m))

* 1d) Diff GMM lag-truncated maxldep(3) -> max_lag=4, maxldep(2) -> max_lag=3
foreach ml in 3 2 {
    local sp = cond(`ml'==3, "diff_lag4", "diff_lag3")
    quietly xtabond n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) maxldep(`ml') noconstant twostep vce(robust)
    matrix b = e(b)
    matrix V = e(V)
    display "ORACLE|abdata|`sp'|L=" e(zrank)
    forvalues j = 1/16 {
        display "ORACLE|abdata|`sp'|B2_" (`j'-1) "=" %23.16e b[1,`j']
        display "ORACLE|abdata|`sp'|SE2_WC_" (`j'-1) "=" %23.16e sqrt(V[`j',`j'])
    }
    estat abond
    matrix A = r(arm)
    display "ORACLE|abdata|`sp'|AR1_2=" %23.16e A[1,2]
    display "ORACLE|abdata|`sp'|AR2_2=" %23.16e A[2,2]
    quietly xtabond n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) maxldep(`ml') noconstant twostep
    estat sargan
    display "ORACLE|abdata|`sp'|HANSEN_J=" %23.16e e(sargan)
    display "ORACLE|abdata|`sp'|DF=" (e(zrank) - e(df_m))
}

* 1e) System GMM 1-step robust (all lags)
quietly xtdpdsys n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) vce(robust)
display "ORACLE|abdata|sys_all|step1|N=" e(N) "|Ng=" e(N_g) "|L=" e(zrank)
matrix b = e(b)
matrix V = e(V)
forvalues j = 1/17 {
    display "ORACLE|abdata|sys_all|B1_" (`j'-1) "=" %23.16e b[1,`j']
    display "ORACLE|abdata|sys_all|SE1_" (`j'-1) "=" %23.16e sqrt(V[`j',`j'])
}
estat abond
matrix A = r(arm)
display "ORACLE|abdata|sys_all|AR1_1=" %23.16e A[1,2]
display "ORACLE|abdata|sys_all|AR2_1=" %23.16e A[2,2]

* 1f) System GMM 2-step Windmeijer WC-robust (all lags) + timing
timer clear 2
forvalues r = 1/5 {
    timer on 2
    quietly xtdpdsys n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) twostep vce(robust)
    timer off 2
}
quietly timer list 2
display "TIMER|abdata|sys_all|ms=" %12.4f (1000.0 * r(t2) / 5.0)
matrix b = e(b)
matrix V = e(V)
forvalues j = 1/17 {
    display "ORACLE|abdata|sys_all|B2_" (`j'-1) "=" %23.16e b[1,`j']
    display "ORACLE|abdata|sys_all|SE2_WC_" (`j'-1) "=" %23.16e sqrt(V[`j',`j'])
}
estat abond
matrix A = r(arm)
display "ORACLE|abdata|sys_all|AR1_2=" %23.16e A[1,2]
display "ORACLE|abdata|sys_all|AR2_2=" %23.16e A[2,2]

quietly xtdpdsys n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) twostep
matrix V = e(V)
forvalues j = 1/17 {
    display "ORACLE|abdata|sys_all|SE2_UNC_" (`j'-1) "=" %23.16e sqrt(V[`j',`j'])
}
estat sargan
display "ORACLE|abdata|sys_all|HANSEN_J=" %23.16e e(sargan)
display "ORACLE|abdata|sys_all|DF=" (e(zrank) - e(df_m) - 1)

* 1g) System GMM lag-truncated maxldep(3), maxldep(2)
foreach ml in 3 2 {
    local sp = cond(`ml'==3, "sys_lag4", "sys_lag3")
    quietly xtdpdsys n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) maxldep(`ml') twostep vce(robust)
    matrix b = e(b)
    matrix V = e(V)
    display "ORACLE|abdata|`sp'|L=" e(zrank)
    forvalues j = 1/17 {
        display "ORACLE|abdata|`sp'|B2_" (`j'-1) "=" %23.16e b[1,`j']
        display "ORACLE|abdata|`sp'|SE2_WC_" (`j'-1) "=" %23.16e sqrt(V[`j',`j'])
    }
    estat abond
    matrix A = r(arm)
    display "ORACLE|abdata|`sp'|AR1_2=" %23.16e A[1,2]
    display "ORACLE|abdata|`sp'|AR2_2=" %23.16e A[2,2]
    quietly xtdpdsys n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) maxldep(`ml') twostep
    estat sargan
    display "ORACLE|abdata|`sp'|HANSEN_J=" %23.16e e(sargan)
    display "ORACLE|abdata|`sp'|DF=" (e(zrank) - e(df_m) - 1)
}

* 1h) Full 6-spec Stata sweep timing (diff/sys x all/maxldep3/maxldep2)
timer clear 3
forvalues r = 1/3 {
    timer on 3
    quietly xtabond n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) noconstant twostep vce(robust)
    quietly xtabond n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) maxldep(3) noconstant twostep vce(robust)
    quietly xtabond n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) maxldep(2) noconstant twostep vce(robust)
    quietly xtdpdsys n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) twostep vce(robust)
    quietly xtdpdsys n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) maxldep(3) twostep vce(robust)
    quietly xtdpdsys n L(0/1).w L(0/2).(k ys) yr1979-yr1984, lags(2) maxldep(2) twostep vce(robust)
    timer off 3
}
quietly timer list 3
display "TIMER|abdata|sweep6|ms=" %12.4f (1000.0 * r(t3) / 3.0)

* ==================== 2. NLSW 1968-1988 nlswork ====================
use nlswork.dta, clear
keep idcode year ln_wage age ttl_exp tenure
drop if missing(ln_wage) | missing(age) | missing(ttl_exp) | missing(tenure)
egen wave = group(year)
gen double agesq = age * age
gen double expsq = ttl_exp * ttl_exp
gen double tensq = tenure * tenure
xtset idcode wave

timer clear 4
forvalues r = 1/3 {
    timer on 4
    quietly xtabond ln_wage age agesq ttl_exp expsq tenure tensq, lags(1) noconstant twostep vce(robust)
    timer off 4
}
quietly timer list 4
display "TIMER|nlswork|diff_all|ms=" %12.4f (1000.0 * r(t4) / 3.0)
matrix b = e(b)
matrix V = e(V)
display "ORACLE|nlswork|diff_all|L=" e(zrank)
forvalues j = 1/7 {
    display "ORACLE|nlswork|diff_all|B2_" (`j'-1) "=" %23.16e b[1,`j']
    display "ORACLE|nlswork|diff_all|SE2_WC_" (`j'-1) "=" %23.16e sqrt(V[`j',`j'])
}
estat abond
matrix A = r(arm)
display "ORACLE|nlswork|diff_all|AR1_2=" %23.16e A[1,2]
display "ORACLE|nlswork|diff_all|AR2_2=" %23.16e A[2,2]
quietly xtabond ln_wage age agesq ttl_exp expsq tenure tensq, lags(1) noconstant twostep
estat sargan
display "ORACLE|nlswork|diff_all|HANSEN_J=" %23.16e e(sargan)
display "ORACLE|nlswork|diff_all|DF=" (e(zrank) - e(df_m))

timer clear 5
forvalues r = 1/3 {
    timer on 5
    quietly xtdpdsys ln_wage age agesq ttl_exp expsq tenure tensq, lags(1) twostep vce(robust)
    timer off 5
}
quietly timer list 5
display "TIMER|nlswork|sys_all|ms=" %12.4f (1000.0 * r(t5) / 3.0)
matrix b = e(b)
matrix V = e(V)
display "ORACLE|nlswork|sys_all|L=" e(zrank)
forvalues j = 1/8 {
    display "ORACLE|nlswork|sys_all|B2_" (`j'-1) "=" %23.16e b[1,`j']
    display "ORACLE|nlswork|sys_all|SE2_WC_" (`j'-1) "=" %23.16e sqrt(V[`j',`j'])
}
estat abond
matrix A = r(arm)
display "ORACLE|nlswork|sys_all|AR1_2=" %23.16e A[1,2]
display "ORACLE|nlswork|sys_all|AR2_2=" %23.16e A[2,2]
quietly xtdpdsys ln_wage age agesq ttl_exp expsq tenure tensq, lags(1) twostep
estat sargan
display "ORACLE|nlswork|sys_all|HANSEN_J=" %23.16e e(sargan)
display "ORACLE|nlswork|sys_all|DF=" (e(zrank) - e(df_m) - 1)
