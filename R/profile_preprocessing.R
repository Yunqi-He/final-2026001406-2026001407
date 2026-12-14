source("R/setup.R"); source("R/utils.R"); compile_rf()
d<-load_credit_data(); xe<-rbind(d$X_val,d$X_test); now<-function() proc.time()[["elapsed"]]
best<-read.csv("results/modern/custom_selected.csv")
rows<-list()
for(rep in 1:5) for(method in c("custom_hist32","custom_tuned")) {
  bins<-if(method=="custom_hist32")32L else best$bins
  depth<-if(method=="custom_hist32")16L else best$depth
  leaf<-if(method=="custom_hist32")5L else best$leaf
  t0<-now(); bd<-bin_features_train_test(d$X_train,xe,bins); pre<-now()-t0
  t0<-now(); r<-fit_predict_rf_omp(bd$X_train,d$y_train,bd$X_test,n_trees=500L,bins=bins,
      max_depth=depth,min_leaf=leaf,mtry=5L,num_threads=8L,base_seed=20261111L)
  wall<-now()-t0
  rows[[length(rows)+1L]]<-data.frame(method=method,rep=rep,binning_seconds=pre,api_wall_seconds=wall,
      core_fit_seconds=r$fit_seconds,core_predict_seconds=r$predict_seconds,end_to_end_seconds=pre+wall)
}
write.csv(do.call(rbind,rows),"results/modern/custom_end_to_end.csv",row.names=FALSE)
