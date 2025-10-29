/******************************************************************************
 * Copyright 2018 The Apollo Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *****************************************************************************/
#pragma once

#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace apollo {
namespace perception {
namespace fusion {

struct DstCommonData {
  // ensure initialize DSTEvidence once
  bool init_ = false;
  // fods frame of discernment 所有互斥、完备的假设组成的全集
  size_t fod_loc_ = 0;
  std::vector<uint64_t> fod_subsets_;  // 假设空间的子集；用uint64_t的二进制位掩码表示；如{A,B,C} → A=001, B=010, C=100, A∪B=011, …

  // for transforming to probability effectively
  std::vector<size_t> fod_subset_cardinalities_; // 每个子集的基数（即bit数）
  std::vector<std::string> fod_subset_names_;
  // for combining two bbas effectively. BBA:basic belief assignment 
  std::vector<std::vector<std::pair<size_t, size_t>>> combination_relations_; // 快速计算两个bba组合时需要的交集/并集索引关系 // 每行 k 存放所有 (i,j) 使得 A[i]∩A[j]=A[k] 哪些 (A,B) 的交集等于C（A∩B=C） 用于 Dempster 融合公式的快速计算
  // for computing support vector effectively
  std::vector<std::vector<size_t>> subset_relations_; // 每行i表示第i个子集的所有“子集索引”（B⊆A） 用于计算信度 Bel(A)
  // for computing plausibility vector effectively
  std::vector<std::vector<size_t>> inter_relations_; // 每行i表示第i个子集有交集的“子集索引” 用于计算似真度 Pl(A)
  std::map<uint64_t, size_t> subsets_ind_map_; // 子集与索引的映射表
};

typedef DstCommonData* DstCommonDataPtr;

// @brief: A singleton class to mange the set of fod subset and the
// intersection relationship between them. 
class DstManager {
 public:
  static DstManager* Instance() {
    static DstManager dst_manager;
    return &dst_manager;
  }
  // brief: app initialization
  // param [in]: app_name
  // param [in]: fod_subsets, hypotheses sets
  // param [in]: fod_subset_names
  // @liuxinyu: 主要是计算假设空间的关系
  bool AddApp(const std::string& app_name,
              const std::vector<uint64_t>& fod_subsets,
              const std::vector<std::string>& fod_subset_names =
                  std::vector<std::string>());
  bool IsAppAdded(const std::string& app_name); // Dst构造时判断以及自检

  DstCommonDataPtr GetAppDataPtr(const std::string& app_name);
  size_t FodSubsetToInd(const std::string& app_name,
                        const uint64_t& fod_subset);
  uint64_t IndToFodSubset(const std::string& app_name, const size_t& ind);

 private:
  DstManager() {}
  void BuildSubsetsIndMap(DstCommonData* dst_data);
  // fod check, put fod in fod_subsets to ensure BBA's validity after
  // default construction.
  void FodCheck(DstCommonData* dst_data);
  // compute the cardinality of fod_subset which means counting set bits in
  // an integer
  void ComputeCardinalities(DstCommonData* st_data);
  bool ComputeRelations(DstCommonData* dst_data);
  void BuildNamesMap(const std::vector<std::string>& fod_subset_names,
                     DstCommonData* dst_data);

 private:
  // Dst data map
  std::map<std::string, DstCommonData> dst_common_data_;

  std::mutex map_mutex_;
};

class Dst {
 public:
  explicit Dst(const std::string& app_name);// @liuxinyu: explicit ： 指定构造函数或转换函数为显式，即它不能用于隐式转换和复制初始化

  // 设置质量分配函数m(A)
  // setter basic belief assignment m(A)
  bool SetBbaVec(const std::vector<double>& bba_vec);
  // strictly require the fod in bba_map is valid
  bool SetBba(const std::map<uint64_t, double>& bba_map);


  // 计算Bel信度函数，pl似真度函数和信度区间(不确定性向量（Pl−Bel）)
  // Bel信度函数是假设空间内元素 子集 的mass函数和
  // Bel(A) = Σ m(B), B⊆A
  // Pl似真度函数是假设空间内元素 交集 的mass函数和
  // Pl(A) = Σ m(B), B∩A≠∅
  // 信度区间[Bel, Pl], uncertainty_vec_ = Pl - Bel
  // Uncertainty = Pl − Bel
  void ComputeSptPlsUct() const;// key 
  // 信度函数映射为概率分布（如 Pignistic Probability）：
  // P(θᵢ) = Σ [m(A)/|A|], ∀θᵢ∈A, A≠∅
  void ComputeProbability() const;// key
  // getter
  const std::vector<double>& GetBbaVec() const { return bba_vec_; }
  const size_t GetBbaSize() const { return bba_vec_.size(); }
  double GetSubsetBfmass(uint64_t fod_subset) const;
  double GetIndBfmass(size_t ind) const;
  const std::vector<double>& GetSupportVec() const { return support_vec_; }
  const std::vector<double>& GetPlausibilityVec() const {
    return plausibility_vec_;
  }
  const std::vector<double>& GetUncertaintyVec() const {
    return uncertainty_vec_;
  }
  const std::vector<double>& GetProbabilityVec() const {
    return probability_vec_;
  }
  std::string PrintBba() const;

  // 实现了Dempster-Shafer合成公式

  friend Dst operator+(const Dst& lhs, const Dst& rhs);// key
  friend Dst operator*(const Dst& dst_evidence, double w);
  std::string Name() const { return app_name_; }

 private:
  void Normalize();
  void SelfCheck() const;

 private:
  std::string app_name_;
  // mutable: because of the lazy computation strategy 永远处于可变的状态
  
  // the construction of following vectors is manual.
  mutable DstCommonDataPtr dst_data_ptr_ = nullptr;
  // mass function
  mutable std::vector<double> bba_vec_;
  // belief function
  mutable std::vector<double> support_vec_;
  // plausibility function
  mutable std::vector<double> plausibility_vec_;
  // 信度区间
  mutable std::vector<double> uncertainty_vec_;
  // 概率
  mutable std::vector<double> probability_vec_;
};

}  // namespace fusion
}  // namespace perception
}  // namespace apollo
