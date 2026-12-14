dir.create(".local/R-library",recursive=TRUE,showWarnings=FALSE)
pkg_type<-if(.Platform$OS.type=="windows" || Sys.info()[["sysname"]]=="Darwin") "binary" else "source"
install.packages(c("Rcpp","ranger","randomForest","fru"),lib=".local/R-library",repos="https://cloud.r-project.org",type=pkg_type)
