import time
import numpy as np
class NoPath(ValueError):pass
class RRTConnect:
    def __init__(self,lower,upper,*,resolution=.01,step=.12,timeout=4.,seed=58):
        self.lower,self.upper=np.asarray(lower),np.asarray(upper)
        self.resolution,self.step,self.timeout=resolution,step,timeout;self.rng=np.random.default_rng(seed)
    def edge(self,a,b,valid,tick):
        for f in np.linspace(0,1,max(1,int(np.ceil(np.max(np.abs(b-a))/self.resolution)))+1):
            tick()
            try:valid(a+f*(b-a))
            except ValueError:return False
        return True
    def plan(self,start,goal,valid,tick=lambda:None):
        start,goal=np.asarray(start,float),np.asarray(goal,float)
        if start.shape!=self.lower.shape or goal.shape!=start.shape:raise NoPath("关节维度不一致")
        for q in (start,goal):
            if not np.isfinite(q).all() or np.any(q<self.lower) or np.any(q>self.upper):raise NoPath("关节限位")
            valid(q)
        if self.edge(start,goal,valid,tick):return np.array([start,goal])
        trees=[([start],[-1]),([goal],[-1])];deadline=time.monotonic()+self.timeout
        def extend(tree,target):
            nodes,parents=tree;i=int(np.argmin([np.linalg.norm(p-target) for p in nodes]))
            delta=target-nodes[i];length=np.linalg.norm(delta);new=nodes[i]+delta*min(1.,self.step/max(length,1e-12))
            if not self.edge(nodes[i],new,valid,tick):return None,False
            nodes.append(new);parents.append(i);return len(nodes)-1,length<=self.step
        def trace(tree,i):
            out=[]
            while i>=0:out.append(tree[0][i]);i=tree[1][i]
            return out[::-1]
        turn=0
        while time.monotonic()<deadline:
            tick();a,b=turn%2,1-turn%2;turn+=1
            i,_=extend(trees[a],self.rng.uniform(self.lower,self.upper))
            if i is None:continue
            while time.monotonic()<deadline:
                j,reached=extend(trees[b],trees[a][0][i])
                if j is None:break
                if reached:
                    pa,pb=trace(trees[a],i),trace(trees[b],j)
                    path=pa+pb[-2::-1] if a==0 else pb+pa[-2::-1];k=0
                    while k<len(path)-2:
                        end=len(path)-1
                        while end>k+1 and not self.edge(path[k],path[end],valid,tick):end-=1
                        path=path[:k+1]+path[end:];k+=1
                    return np.array(path)
        raise NoPath("未找到避障路径")
