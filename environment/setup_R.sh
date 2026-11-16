#!/usr/bin/env bash
# Install the R packages for Study 1. Run once.
# Pins xgboost to 1.7.11.1 so results are not affected by the 3.x API change.
Rscript -e 'pkgs <- c("dplyr","tidyr","purrr","caret","ROSE","lightgbm","randomForest","e1071","pROC","lime","shapviz","Matrix","ggplot2","mice","haven","foreign","remotes");
            for (p in pkgs) if (!requireNamespace(p, quietly=TRUE)) install.packages(p, repos="https://cloud.r-project.org")'
Rscript -e 'remotes::install_version("xgboost", version="1.7.11.1", repos="https://cloud.r-project.org")'
