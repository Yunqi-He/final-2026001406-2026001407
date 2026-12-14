# Fru 1.0.1 has fixed leaf/depth controls: compare to a separate matched native RF.
source("R/setup.R"); source("R/utils.R")
suppressPackageStartupMessages({library(fru); library(ranger)})
d <- load_credit_data(); xe <- as.data.frame(rbind(d$X_val,d$X_test)); x <- as.data.frame(d$X_train)
seeds <- 20261111L + 0:4; now <- function() proc.time()[["elapsed"]]
fit <- function(method,s,th,trees=500L) {
  set.seed(s)
  if (method == "fru_vote") fru::fru(x,factor(d$y_train,levels=0:1),trees=trees,tries=5L,
      forest=TRUE,oob=FALSE,importance=FALSE,threads=th)
  else ranger::ranger(x=x,y=factor(d$y_train,levels=0:1),num.trees=trees,mtry=5L,
      probability=FALSE,min.node.size=1L,min.bucket=1L,max.depth=0L,oob.error=FALSE,num.threads=th,seed=s)
}
predict_p <- function(model,method,th) {
  if (method == "fru_vote") predict(model,xe,votes=TRUE,threads=th)[,"1"] / 500
  else rowMeans(predict(model,xe,num.threads=th,predict.all=TRUE)$predictions == 2L)
}
invisible(fit("fru_vote",seeds[1],8L,20L))
speed <- list(); preds <- list(); quality <- list()
cases <- expand.grid(method=c("fru_vote","ranger_vote_full"),threads=c(1L,4L,8L),stringsAsFactors=FALSE)
for (rep in 1:3) {
  set.seed(6000+rep)
  for (i in sample(seq_len(nrow(cases)))) {
    z<-cases[i,]; gc(); t0<-now(); m<-fit(z$method,seeds[1],z$threads); ft<-now()-t0
    t0<-now(); p<-predict_p(m,z$method,z$threads); pt<-now()-t0
    speed[[length(speed)+1L]]<-data.frame(z,rep=rep,fit_seconds=ft,predict_seconds=pt,total_seconds=ft+pt,
        val_ap=compute_ap(d$y_val,p[1:6000]),test_ap=compute_ap(d$y_test,p[6001:12000]))
    cat(sprintf("native %s %dt fit=%.3f\n",z$method,z$threads,ft))
  }
}
write.csv(do.call(rbind,speed),"results/modern/speed_fru_raw.csv",row.names=FALSE)
metric <- function(y,p,t) {
  a<-unlist(compute_metrics(y,p,t)); names(a)<-sub("_05$","",names(a))
  as.list(c(a,cost=sum(p>=t & y==0L)+5*sum(p<t & y==1L)))
}
for(s in seeds) for(method in cases$method[1:2]) {
  t0<-now(); m<-fit(method,s,8L); ft<-now()-t0; t0<-now(); p<-predict_p(m,method,8L); pt<-now()-t0
  pv<-p[1:6000]; pe<-p[6001:12000]; grid<-seq(0,1,0.005)
  th<-grid[which.min(vapply(grid,function(t) sum(pv>=t & d$y_val==0L)+5*sum(pv<t & d$y_val==1L),numeric(1)))]
  a<-metric(d$y_val,pv,th); names(a)<-paste0("val_",names(a))
  b<-metric(d$y_test,pe,th); names(b)<-paste0("test_",names(b))
  c<-metric(d$y_test,pe,.5); names(c)<-paste0("fixed_",names(c))
  quality[[length(quality)+1L]]<-as.data.frame(c(list(method=method,seed=s,threads=8,n_trees=500,train_rows=18000,
      fit_seconds=ft,predict_seconds=pt,resample_seconds=0,threshold=th),a,b,c))
  preds[[length(preds)+1L]]<-data.frame(method=method,seed=s,partition=rep(c("validation","test"),each=6000),
      row_in_partition=rep(0:5999,2),y=c(d$y_val,d$y_test),probability=p)
  cat(sprintf("native quality %s %d AP=%.4f\n",method,s,compute_ap(d$y_test,pe)))
}
write.csv(do.call(rbind,quality),"results/modern/quality_fru_raw.csv",row.names=FALSE)
write.csv(do.call(rbind,preds),"results/modern/predictions_fru.csv",row.names=FALSE)
capture.output(sessionInfo(),file="results/modern/fru_sessionInfo.txt")
