import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
fig,axes=plt.subplots(2,1,figsize=(11.5,5.7))
fig.subplots_adjust(top=.77,bottom=.18,left=.085,right=.96,hspace=.78)
fig.text(.032,.925,'Когда сеть тратит проверки',fontsize=19,weight='bold',color='#182d43')
fig.text(.032,.85,'Доля траекторий с проверкой в каждом блоке  ·  512 траекторий на строку  ·  полоса сверху отмечает время перемены',fontsize=11,color='#415469')
cmap=LinearSegmentedColormap.from_list('time',['#eef3f8','#7fced0','#004d59'])
for ax,title,world,lo,hi in zip(axes,['Возможность улучшения сохраняется с 21-го блока','Возможность улучшения учащается с 9-го по 24-й блок'],['middle','return'],[21,9],[48,24]):
    x=[]
    for s in (41,53,67):
        with np.load(f'raw/exam{s}.npz') as u:x.append((u[world+'_own'][:,:,0]>0).mean(0))
    im=ax.imshow(x,extent=(.5,48.5,3.5,.5),aspect='auto',vmin=0,vmax=1,cmap=cmap,interpolation='nearest')
    ax.plot([lo-.5,hi+.5],[1.055]*2,lw=5,transform=ax.get_xaxis_transform(),clip_on=False,color='#ca6a2c',solid_capstyle='butt')
    ax.hlines([1.5,2.5],.5,48.5,color='white',linewidth=2)
    ax.set(yticks=[1,2,3],yticklabels=['№ 41','№ 53','№ 67'],xticks=[1,4,8,12,16,20,24,28,32,36,40,44,48])
    ax.set_title(title,loc='left',pad=18,color='#182d43',fontsize=12,weight='bold')
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=7)
bar=fig.colorbar(im,cax=fig.add_axes([.32,.068,.4,.023]),orientation='horizontal')
bar.set_ticks([0,.25,.5,.75,1],labels=['0%','25%','50%','75%','100%'])
bar.outline.set_visible(False);bar.ax.tick_params(length=0)
fig.savefig('results/timing.png',dpi=150)
