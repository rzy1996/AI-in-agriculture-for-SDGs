# 加载所需包
library(tm)          # 文本挖掘
library(plyr)        # 数据处理
library(cluster)     # 聚类分析
library(labdsv)      # 排序和多元分析
library(vegan)       # 排序方法
library(dendextend)  # 美化树状图
library(plotrix)     # 绘图工具
library(openxlsx)    # 写入Excel文件

# 设置工作目录（请根据实际路径修改）
setwd("C:/Users/Dell/Desktop/AI in agriculture for SDGs/word_analysis/txt_files/article_words")

# ---- 1. 导入所有文章并存储到列表 ----
all_titles <- list.files()                     # 获取所有文件名
papers_titles <- all_titles                     # 直接使用全部文件，不筛选
npapers <- length(papers_titles)                 # 文章总数
end <- npapers
start <- 1

articles <- list()                               # 存储每个文章的词频数据框
article_length <- c()                             # 存储每篇文章的总词数

for (i in start:end) {
  try({
    doc <- scan(papers_titles[i], what = "character", sep = "\n")   # 读取txt
    doc <- paste(doc, collapse = " ")                                # 合并为字符串
    doc <- gsub("- ", "", doc)                                        # 取消连字符
    doc <- gsub('\f', " ", doc)                                       # 去除换页符
    doc <- gsub("[^A-Za-z[:space:]]", " ", doc)                       # 只保留字母和空格
    doc <- gsub(" +", " ", doc)                                       # 合并多个空格
    doc <- gsub('\n', " ", doc)                                       # 去除换行符
    doc <- trimws(doc)                                                # 去除首尾空格
    doc <- tolower(doc)                                               # 转为小写
    words <- strsplit(doc, " ")[[1]]                                   # 分割为单词向量
    
    # 创建词频表
    articles[[i]] <- as.data.frame(table(words), stringsAsFactors = FALSE)
    wn <- nrow(articles[[i]])                                         # 不同词的数量
    article_length <- c(article_length, wn)                           # 记录
    names(articles)[i] <- papers_titles[i]                            # 命名列表元素
    print(i)
  })
}

# ---- 2. 将词频数据框转换为以词为行名的列表 ----
words_as_index <- function(data_frame, i) {
  df <- as.data.frame(data_frame[[i]]$Freq)
  colnames(df) <- names(data_frame[i])
  rownames(df) <- data_frame[[i]]$words
  return(df)
}

words_frequencies <- list()
j <- 0
deleted_papers <- 0
new_articles <- articles

for (i in start:end) {
  print(i)
  if (length(rownames(articles[[i]])) != 0) {
    j <- j + 1
    words_frequencies[[j]] <- words_as_index(articles, i)
  } else {
    print(paste0("The ", i, "th list-entry is empty - file: ", papers_titles[i]))
    deleted_papers <- deleted_papers + 1
    new_articles <- new_articles[-i]
  }
}

npapers <- npapers - deleted_papers
end <- npapers
articles <- new_articles

# ---- 3. 合并所有文章的词频为一个数据框 ----
for (i in 1:(length(words_frequencies) - 1)) {
  if (i == 1) {
    df1 <- words_frequencies[[i]]
    df2 <- words_frequencies[[i + 1]]
  } else {
    df2 <- words_frequencies[[i + 1]]
  }
  df1 <- merge(df1, df2, all = TRUE, by = "row.names", sort = FALSE)
  rownames(df1) <- df1[, 1]      # 恢复行名为词
  df1 <- df1[, -1]               # 删除第一列（原row.names列）
  print(i)
}
allwords <- df1
rm(df1, df2)

# ---- 4. 构建丰度表 ----
word_vector <- sort(rownames(allwords))
word_vector <- word_vector[nchar(word_vector) < 20]   # 筛选长度小于20的词
word_levels <- word_vector

word_df <- data.frame(words = word_levels, stringsAsFactors = FALSE)

for (j in 1:end) {
  article <- articles[[j]]
  article_filtered <- article[article$words %in% word_levels, , drop = FALSE]
  word_df <- merge(word_df, article_filtered, by = "words", all.x = TRUE)
  print(j)
}

word_df <- word_df[, 2:(npapers + 1)]          # 移除第一列（词列）
rownames(word_df) <- word_levels                # 设置行名为词
colnames(word_df) <- names(articles)[1:npapers] # 设置列名为文章名

# 将NA替换为0
for (i in 1:npapers) {
  word_df[is.na(word_df[, i]), i] <- 0
}

# 按文章总词数标准化（每千词频率）
word_df <- sweep(word_df, 2, article_length, "/") * 1000

# ---- 5. 筛选高频词（出现频率足够高的词） ----
rows_number <- nrow(word_df)
top <- round(nrow(word_df) * 0.2, 0)   # 选取前20%的词
freq <- 1
while (rows_number >= top) {
  moritz <- word_df[apply(word_df > 0, 1, sum) > freq, , drop = FALSE]
  rows_number <- nrow(moritz)
  freq <- freq + 1
}
freq <- freq - 1
paste0("The higher frequency to get the top20 is ", freq)

abundance <- word_df[apply(word_df > 0, 1, sum) > freq, , drop = FALSE]
abundancet <- t(abundance)                         # 转置为文章×词
abundancet <- abundancet[rowSums(abundancet) > 0, , drop = FALSE]   # 移除全零行
abundancet <- log(abundancet + 1)                   # 对数转换

# ---- 6. DCA排序 ----
model <- decorana(abundancet, iweigh = 0, ira = 0)
plot(model)

# ---- 7. 层次聚类 ----
set.seed(123)
modelclust <- agnes(abundancet, method = "ward")

# 确定最大可行簇数（避免出现空簇）
nk <- 2
cutmodel_values <- list()
for (i in 2:30) {
  cutmodel <- cutree(modelclust, k = nk)
  elements_incluster <- table(cutmodel)
  
  cluster_below_number <- FALSE
  gus <- c()
  for (j in 1:nk) {
    num_elements <- as.numeric(elements_incluster[j])
    gus <- c(gus, num_elements)
    if (num_elements < 1) {
      cluster_below_number <- TRUE
      break
    }
  }
  if (cluster_below_number) break
  
  cutmodel_values[[i]] <- gus
  print(elements_incluster)
  nk <- nk + 1
}
nk <- nk - 1
paste0("The maximum number of clusters is ", nk)

# 绘制簇分布条形图
num_rows <- nk
num_columns <- nk
cutmodel_m <- matrix(NA, nrow = num_rows, ncol = num_columns)
for (i in 2:num_rows) {
  cutmodel_m[i, 1:length(cutmodel_values[[i]])] <- cutmodel_values[[i]]
}
cutmodel_m <- cutmodel_m[-1, , drop = FALSE]

# 定义颜色向量（22色，足够覆盖可能的最大簇数）
colores <- c("#FF0000", "#008000", "#800000", "#0000FF", "#808000", "#FF00FF",
             "#800080", "#008080", "#000080", "#FFA500", "#A52A2A", "#8B4513", 
             "#DC143C", "#DA70D6", "#7FFF00", "#D2691E", "#00CED1", "#9400D3", 
             "#FFD700", "#ADFF2F", "#FF69B4", "#CD5C5C")

number_of_clusters <- 10        # 可以自行调整，仅用于演示
nk_bar <- number_of_clusters - 1
if (nk_bar > nrow(cutmodel_m)) nk_bar <- nrow(cutmodel_m)

barplot(t(cutmodel_m[1:nk_bar, 1:(nk_bar + 1)]),
        beside = TRUE,
        horiz = TRUE,
        col = colores[1:(nk_bar + 1)],
        legend.text = paste("Cluster", 1:(nk_bar + 1)),
        args.legend = list(x = "topright", bty = "n", title = "Clusters"),
        xlab = "Frequency",
        ylab = "Number of clusters",
        names.arg = paste((1:nk_bar) + 1),
        main = "Distribution of clusters")

# ---- 8. 选择最终簇数并计算指示种 ----
nk <- 8   # 根据实际需要调整
cutmodel <- cutree(modelclust, k = nk)
table(cutmodel)

temp5 <- indval(abundancet, cutmodel, numitr = 1000)
summary(temp5)

# 提取DCA坐标
achsen <- model$cproj[, 1:2]

# 合并指示值、p值、词名和DCA坐标
cluster_dca <- cbind(round(temp5$indval, 2), temp5$pval, names(temp5$pval), achsen)
colnames(cluster_dca) <- c(paste0("Cluster", 1:nk), "pval", "word", "DCA1", "DCA2")
cluster_dca <- as.data.frame(cluster_dca, stringsAsFactors = FALSE)
cluster_dca$DCA1 <- as.numeric(cluster_dca$DCA1)
cluster_dca$DCA2 <- as.numeric(cluster_dca$DCA2)
cluster_dca$pval <- as.numeric(cluster_dca$pval)

# 筛选p<0.05的词
cluster_dcap <- cluster_dca[cluster_dca$pval < 0.05, ]

# 基于各簇平均丰度>0.01进一步筛选
final_cluster <- cluster_dcap[apply(cluster_dcap[, 1:nk], 1, mean) > 0.01, ]

# ---- 构建代表词标签数据框 ----
wordnumber <- 5
subsets <- list()
for (i in 1:nk) {
  ord <- order(final_cluster[, i], decreasing = TRUE)[1:wordnumber]
  subsets[[i]] <- final_cluster[ord, ]
  subsets[[i]]$cluster <- i
}
# 合并所有代表词到一个数据框
label_df <- do.call(rbind, subsets)
# 添加颜色列
label_df$color <- colores[label_df$cluster]

# ---- 绘制DCA基础图（不含标签）并添加椭圆 ----
par(xpd = TRUE)
par(mar = c(4, 4, 0.2, 0.2))
xlim <- c(min(label_df$DCA1) - 0.6, max(label_df$DCA1) + 0.3)
ylim <- c(min(label_df$DCA2) - 0.3, max(label_df$DCA2) - 0)
plot(label_df$DCA1, label_df$DCA2,
     xlim = xlim, ylim = ylim,
     xlab = "DCA1", ylab = "DCA2", type = "n")

# 添加椭圆（基于原始代表词坐标）
cc <- label_df
coordinates <- cc[, c("DCA1", "DCA2")]
clusteros <- cc$cluster
rownames(coordinates) <- rownames(cc)

compute_angle <- function(cov_matrix) {
  eig <- eigen(cov_matrix)
  max_eigenvector <- eig$vectors[, 1]
  angle <- atan2(max_eigenvector[2], max_eigenvector[1]) * 180 / pi
  return(angle)
}

for (i in unique(clusteros)) {
  cluster_points <- coordinates[clusteros == i, , drop = FALSE]
  if (nrow(cluster_points) > 1) {
    cov_matrix <- cov(cluster_points[, c("DCA1", "DCA2")])
    angle <- compute_angle(cov_matrix)
    center_x <- mean(cluster_points$DCA1)
    center_y <- mean(cluster_points$DCA2)
    color_with_alpha <- rgb(t(col2rgb(colores[i])) / 255, alpha = 0.2)
    draw.ellipse(x = center_x, y = center_y,
                 a = sd(cluster_points$DCA1) * 2.5,
                 b = sd(cluster_points$DCA2) * 2,
                 border = NA, col = color_with_alpha, lwd = 1, angle = angle)
  }
}

# 绘制所有标签（初始位置）
text(label_df$DCA1, label_df$DCA2, labels = rownames(label_df),
     col = label_df$color, cex = 1, font = 1, family = "sans")

# ---- 交互式手动调整标签位置 ----
cat("\n是否手动调整标签位置？(y/n): ")
ans <- readline()
if (tolower(ans) == "y") {
  # 复制一份坐标用于交互调整
  adj_coords <- label_df[, c("DCA1", "DCA2")]
  rownames(adj_coords) <- rownames(label_df)

  # 重绘背景（不含标签）
  plot(label_df$DCA1, label_df$DCA2,
       xlim = xlim, ylim = ylim,
       xlab = "DCA1", ylab = "DCA2", type = "n")
  # 重绘椭圆
  for (i in unique(clusteros)) {
    cluster_points <- coordinates[clusteros == i, , drop = FALSE]
    if (nrow(cluster_points) > 1) {
      cov_matrix <- cov(cluster_points[, c("DCA1", "DCA2")])
      angle <- compute_angle(cov_matrix)
      center_x <- mean(cluster_points$DCA1)
      center_y <- mean(cluster_points$DCA2)
      color_with_alpha <- rgb(t(col2rgb(colores[i])) / 255, alpha = 0.2)
      draw.ellipse(x = center_x, y = center_y,
                   a = sd(cluster_points$DCA1) * 2.5,
                   b = sd(cluster_points$DCA2) * 2,
                   border = NA, col = color_with_alpha, lwd = 1, angle = angle)
    }
  }

  # 绘制当前标签
  text(adj_coords$DCA1, adj_coords$DCA2, labels = rownames(adj_coords),
       col = label_df$color, cex = 1, font = 1)

  cat("\n交互调整模式已启动：\n")
  cat("  1. 左键点击要移动的标签附近（程序会自动选择最近的标签）。\n")
  cat("  2. 再左键点击目标位置，标签即移动到该处。\n")
  cat("  3. 重复以上步骤。\n")
  cat("  4. 点击鼠标右键（或按ESC）退出调整。\n")

  repeat {
    # 第一步：选择标签
    pt1 <- locator(1)
    if (is.null(pt1)) break   # 右键退出

    # 计算点击位置与所有标签的距离
    dists <- sqrt((adj_coords$DCA1 - pt1$x)^2 + (adj_coords$DCA2 - pt1$y)^2)
    nearest_idx <- which.min(dists)
    nearest_word <- rownames(adj_coords)[nearest_idx]

    # 高亮选中的标签（用圆圈标记）
    points(adj_coords$DCA1[nearest_idx], adj_coords$DCA2[nearest_idx],
           col = "red", cex = 2, lwd = 2)

    # 第二步：选择新位置
    pt2 <- locator(1)
    if (is.null(pt2)) break   # 右键退出

    # 更新坐标
    adj_coords$DCA1[nearest_idx] <- pt2$x
    adj_coords$DCA2[nearest_idx] <- pt2$y

    # 重绘整个图形（刷新）
    plot(label_df$DCA1, label_df$DCA2,
         xlim = xlim, ylim = ylim,
         xlab = "DCA1", ylab = "DCA2", type = "n")
    # 重绘椭圆
    for (i in unique(clusteros)) {
      cluster_points <- coordinates[clusteros == i, , drop = FALSE]
      if (nrow(cluster_points) > 1) {
        cov_matrix <- cov(cluster_points[, c("DCA1", "DCA2")])
        angle <- compute_angle(cov_matrix)
        center_x <- mean(cluster_points$DCA1)
        center_y <- mean(cluster_points$DCA2)
        color_with_alpha <- rgb(t(col2rgb(colores[i])) / 255, alpha = 0.2)
        draw.ellipse(x = center_x, y = center_y,
                     a = sd(cluster_points$DCA1) * 2.5,
                     b = sd(cluster_points$DCA2) * 2,
                     border = NA, col = color_with_alpha, lwd = 1, angle = angle)
      }
    }
    # 重绘所有标签
    text(adj_coords$DCA1, adj_coords$DCA2, labels = rownames(adj_coords),
         col = label_df$color, cex = 1, font = 1, family = "sans")
  }

  cat("交互调整结束。\n")
}

# ---- 9. 绘制树状图（在新窗口中打开，以免覆盖DCA图） ----
dev.new()  # 新建图形窗口
dend <- as.dendrogram(modelclust)
# 如果不想在图上显示文章名，可以取消下一行的注释
labels(dend) <- rep("", length(labels(dend)))
dend <- color_branches(dend, k = nk, col = colores[1:nk])   # 使用统一的颜色向量
plot(dend)

# ---- 10. 提取每个簇的子枝图及成员信息（修复下标越界） ----
sub_dend <- get_subdendrograms(dend, k = nk)

clusters <- list()
site_names <- list()
member_count <- list()
clusters_length <- c()

for (i in 1:length(sub_dend)) {
  clusters[[i]] <- sub_dend[[i]]
  site_names[[i]] <- labels(clusters[[i]])
  clusters_length <- c(clusters_length, length(site_names[[i]]))
  
  # 保存该簇总论文数
  member_count[[i]] <- list(total = length(site_names[[i]]))
  
  # 如果不是叶子节点（即有子分支），则提取前两个分支
  if (!is.leaf(clusters[[i]]) && length(clusters[[i]]) >= 2) {
    for (j in 1:2) {
      member_count[[i]][[paste0("branch", j)]] <- length(labels(clusters[[i]][[j]]))
    }
  } else {
    # 叶子节点（只有一篇论文），只有一个分支
    member_count[[i]]$branch1 <- length(site_names[[i]])
  }
}

# ---- 11. 生成包含文章、簇和代表性词的表格 ----
grupos <- data.frame(article = rownames(abundancet), Cluster = cutmodel, stringsAsFactors = FALSE)
grupos$palabras <- NA
for (i in 1:nrow(grupos)) {
  cluster_id <- grupos$Cluster[i]
  palabras_for_cluster <- rownames(subsets[[cluster_id]])
  grupos$palabras[i] <- paste(palabras_for_cluster, collapse = ", ")
}

# 保存Excel文件（请根据实际需要修改路径）
setwd("C:/Users/Dell/Desktop/AI in agriculture for SDGs/word_analysis/")   # 修改为您的输出目录
write.xlsx(grupos, "all_articles_clusters.xlsx", rowNames = FALSE)

# 最终提示
cat("分析完成！DCA图（含椭圆，标签位置可手动调整）和树状图已生成，文章-簇对应表已保存为Excel文件。\n")