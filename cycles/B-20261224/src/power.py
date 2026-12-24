from scipy.stats import t,nct
for n in range(5,30):
    threshold=t.ppf(1-.025/2,n-1)
    power=nct.sf(threshold,n-1,n**.5)+nct.cdf(-threshold,n-1,n**.5)
    print(n,round(power,6))
    if power>=.90:break
