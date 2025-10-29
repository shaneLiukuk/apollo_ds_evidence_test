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
#include "dst_evidence.h"

#include <algorithm>
#include <bitset>
#include <numeric>
#include <boost/format.hpp>

#include "log.h"

namespace apollo {
namespace perception {
namespace fusion {

bool DstManager::AddApp(const std::string &app_name,
                        const std::vector<uint64_t> &fod_subsets,
                        const std::vector<std::string> &fod_subset_names) {
  // NOTE(@liuxinyu): Dst_common_data 与　app_name 构成map图
  if (dst_common_data_.find(app_name) != dst_common_data_.end()) {
    AWARN << boost::format("Dst %s was added!") % app_name;
  }
  // data的假设空间初始化赋值
  DstCommonData dst_data;
  dst_data.fod_subsets_ = fod_subsets; // 二进制掩码集合
  
  /*
   * Build the subsets index map.
   dst_data.subsets_ind_map_
   1 0
   2 1
   4 2
   3 3
   7 4  
   */
  BuildSubsetsIndMap(&dst_data);
  if (dst_data.subsets_ind_map_.size() != dst_data.fod_subsets_.size()) {
    AERROR << boost::format(
                  "Dst %s: The input fod subsets"
                  " have repetitive elements.") %
                  app_name;
    return false;
  }
  // NOTE(@liuxinyu): 补上全集,记录在fod_loc_ = dst_data.fod_subsets_.size()
  /*
   dst_data.subsets_ind_map_
   1 0
   2 1
   4 2
   3 3
   7 4  
   17 5
   */
  FodCheck(&dst_data);
  // NOTE(@liuxinyu): 统计每个子集中元素个数,比如 F111=1, FA18=1, P3C=1, FAST= （F111 | FA18） = 2, UNKNOWN=(F111 | FA18 | P3C) = 3
  // dst_data.fod_subset_cardinalities_
  ComputeCardinalities(&dst_data);
  // NOTE(@liuxinyu): 
  //　计算假设空间的元素基数，区分单元素和混合元素
  //　subset_relations 子集
  //  inter_relations　交集
  // combination_relations_ 包含该元素的一对交集，交集对的前后可以对调
  if (!ComputeRelations(&dst_data)) {
    return false;
  }
  dst_data.init_ = true;

  // fod_subset_names 赋值给　dst_data的成员变量
  BuildNamesMap(fod_subset_names, &dst_data);

  std::lock_guard<std::mutex> lock(map_mutex_);
  dst_common_data_[app_name] = dst_data;
  return true;
}

bool DstManager::IsAppAdded(const std::string &app_name) {
  auto iter = dst_common_data_.find(app_name);
  if (iter == dst_common_data_.end()) {
    return false;
  }
  return iter->second.init_;
}

DstCommonDataPtr DstManager::GetAppDataPtr(const std::string &app_name) {
  if (!IsAppAdded(app_name)) {
    AERROR << "app_name is not available";
    return nullptr;
  }
  auto iter = dst_common_data_.find(app_name);
  if (iter != dst_common_data_.end()) {
    return &iter->second;
  }
  return nullptr;
}

size_t DstManager::FodSubsetToInd(const std::string &app_name,
                                  const uint64_t &fod_subset) {
  auto iter0 = dst_common_data_.find(app_name);
  ACHECK(iter0 != dst_common_data_.end());
  auto iter = iter0->second.subsets_ind_map_.find(fod_subset);
  ACHECK(iter != iter0->second.subsets_ind_map_.end());
  return iter->second;
}

uint64_t DstManager::IndToFodSubset(const std::string &app_name,
                                    const size_t &ind) {
  auto iter = dst_common_data_.find(app_name);
  ACHECK(iter != dst_common_data_.end());
  return iter->second.fod_subsets_[ind];
}

void DstManager::BuildSubsetsIndMap(DstCommonData *dst_data) {
  dst_data->subsets_ind_map_.clear();
  for (size_t i = 0; i < dst_data->fod_subsets_.size(); ++i) {
    dst_data->subsets_ind_map_[dst_data->fod_subsets_[i]] = i;
  }
}

void DstManager::FodCheck(DstCommonData *dst_data) {
  uint64_t fod = 0;
  for (auto fod_subset : dst_data->fod_subsets_) {
    fod |= fod_subset;
  }
  dst_data->fod_loc_ = dst_data->fod_subsets_.size();
  auto find_res = dst_data->subsets_ind_map_.insert(
      std::make_pair(fod, dst_data->fod_subsets_.size()));
  if (find_res.second) {
    dst_data->fod_subsets_.push_back(fod);
  } else {
    dst_data->fod_loc_ = find_res.first->second;
  }
}

//子集的基数（cardinality）是指子集中元素的数量。在二进制表示中，基数对应于整数中设置为1的位数。 
// 1. 概率化（ComputeProbability）: 信度函数 m(A) 转为 Pignistic 概率时，需要除以子集的基数：
//  P(A) = ∑ (m(B) / |B|) for all B ⊆ A
// 2.权重修正（例如加权融合）: 在某些融合算法中，可能需要根据子集的基数调整其权重，以反映其重要性或置信度。
// 用基数比修正每个子集对概率的贡献，避免多元素集合的过度放大
// intersection_card / fod_subset_cardinalities[b_ind];
void DstManager::ComputeCardinalities(DstCommonData *dst_data) {
  auto count_set_bits = [](uint64_t fod_subset) {
    size_t count = 0;
    while (fod_subset) {
      fod_subset &= (fod_subset - 1);
      ++count;
    }
    return count;
  };
  dst_data->fod_subset_cardinalities_.reserve(dst_data->fod_subsets_.size());
  for (auto fod_subset : dst_data->fod_subsets_) {
    dst_data->fod_subset_cardinalities_.push_back(count_set_bits(fod_subset)); // 计算概率时使用
  }
}

// 预计算所有子集之间的集合关系 在计算合成时operator+降低时间复杂度
bool DstManager::ComputeRelations(DstCommonData *dst_data) {
  auto reserve_space = [](std::vector<std::vector<size_t>> &relations,
                          size_t size) {
    relations.clear();
    relations.resize(size);
    for (auto &relation : relations) {
      relation.reserve(size);
    }
  };
  // n * n 空间预分配
  reserve_space(dst_data->subset_relations_, dst_data->fod_subsets_.size());
  reserve_space(dst_data->inter_relations_, dst_data->fod_subsets_.size());
  // reserve space for combination_relations
  // n * n^2 空间预分配
  dst_data->combination_relations_.clear();
  dst_data->combination_relations_.resize(dst_data->fod_subsets_.size());
  for (auto &combination_relation : dst_data->combination_relations_) {
    combination_relation.reserve(2 * dst_data->fod_subsets_.size());
  }
  for (size_t i = 0; i < dst_data->fod_subsets_.size(); ++i) {
    uint64_t fod_subset = dst_data->fod_subsets_[i];
    auto &subset_inds = dst_data->subset_relations_[i];
    auto &inter_inds = dst_data->inter_relations_[i];

    for (size_t j = 0; j < dst_data->fod_subsets_.size(); ++j) {
      // 并集 A∪B : A | B == A (包含关系) B⊆A
      //即如果集合 B 的所有元素都在 A 里，就说明 B 是 A 的子集。→ 把 j（B 的索引）记录到 subset_relations_[i]。
      // 对于每个集合 Aᵢ，记录所有满足 B⊆Aᵢ 的 B 索引。
      // 计算 Bel(Aᵢ) 时要对这些 m(B) 求和。
      if ((fod_subset | dst_data->fod_subsets_[j]) == fod_subset) {
        subset_inds.push_back(j);
      }
      // 交集 A∩B ： A & B != 0 (交集非空) A∩B≠∅
      // 即如果集合 A 和 B 之间至少有一个共同的元素，就说明它们有交集。→ 把 j（B 的索引）记录到 inter_relations
      // 对于每个集合 Aᵢ，记录所有与它有交集的 B。
      // 计算 Pl(Aᵢ) 时对这些 m(B) 求和。
      uint64_t inter_res = fod_subset & dst_data->fod_subsets_[j];
      if (inter_res) {
        inter_inds.push_back(j);
        /*
        dst_data.subsets_ind_map_
        1 0
        2 1
        4 2
        3 3
        7 4  
        17 5
        */
        auto find_res = dst_data->subsets_ind_map_.find(inter_res);
        if (find_res == dst_data->subsets_ind_map_.end()) {
          AERROR << boost::format(
              "Dst: The input set "
              "of fod subsets has no closure under the operation "
              "intersection");
          return false;
        }
        // find_res->second是subsets_ind_map_的索引值
        // 把 (i,j) 这对存进 combination_relations_[k]，表示「Aᵢ ∩ Aⱼ = Aₖ」
        // 遍历所有 (i,j) 对，预先计算好每个交集结果 k 的所有 (i,j) 组合
        // m3(C) = Σ m1(A)m2(B), ∀A∩B=C 用于 Dempster 融合公式的快速计算
        dst_data->combination_relations_[find_res->second].push_back(
            std::make_pair(i, j));
      }
    }
  }
  return true;
}

void DstManager::BuildNamesMap(const std::vector<std::string> &fod_subset_names,
                               DstCommonData *dst_data) {
  // reset and reserve space
  dst_data->fod_subset_names_.clear();
  dst_data->fod_subset_names_.resize(dst_data->fod_subsets_.size());
  /*
  ​​位掩码转字符串​​：
  假设 fod_subsets_[i]存储的是类似前面枚举中的位掩码值（如 FAST = 3）
  std::bitset会将其转换为 64 位的二进制表示
  例如：3→ "000...011"（前面 62 个 0，最后两位 1）
   */
  // 方便可视化和定位调试
  for (size_t i = 0; i < dst_data->fod_subsets_.size(); ++i) {
    dst_data->fod_subset_names_[i] =
        std::bitset<64>(dst_data->fod_subsets_[i]).to_string();
  }
  // set fod to unknown
  dst_data->fod_subset_names_[dst_data->fod_loc_] = "unknown";
  for (size_t i = 0;
       i < std::min(fod_subset_names.size(), dst_data->fod_subsets_.size());
       ++i) {
    dst_data->fod_subset_names_[i] = fod_subset_names[i];
  }
}

// Dst 构造
Dst::Dst(const std::string &app_name) : app_name_(app_name) {
  if (DstManager::Instance()->IsAppAdded(app_name)) {
    dst_data_ptr_ = DstManager::Instance()->GetAppDataPtr(app_name);
    // default BBA provide no more evidence
    bba_vec_.resize(dst_data_ptr_->fod_subsets_.size(), 0.0);
    bba_vec_[dst_data_ptr_->fod_loc_] = 1.0;
  }
}

void Dst::SelfCheck() const {
  ACHECK(DstManager::Instance()->IsAppAdded(app_name_));
  if (dst_data_ptr_ == nullptr) {
    dst_data_ptr_ = DstManager::Instance()->GetAppDataPtr(app_name_);
    CHECK_NOTNULL(dst_data_ptr_);
    bba_vec_.resize(dst_data_ptr_->fod_subsets_.size(), 0.0);
    bba_vec_[dst_data_ptr_->fod_loc_] = 1.0;
  }
}

double Dst::GetSubsetBfmass(uint64_t fod_subset) const {
  SelfCheck();
  size_t idx = DstManager::Instance()->FodSubsetToInd(app_name_, fod_subset);
  return bba_vec_[idx];
}

double Dst::GetIndBfmass(size_t ind) const {
  SelfCheck();
  return bba_vec_[ind];
}

bool Dst::SetBbaVec(const std::vector<double> &bba_vec) {
  SelfCheck();
  if (bba_vec.size() != dst_data_ptr_->fod_subsets_.size()) {
    AERROR << boost::format("input bba_vec size: %d !=  Dst subsets size: %d") %
                  bba_vec.size() % dst_data_ptr_->fod_subsets_.size();
    return false;
  }
  // check belief mass valid
  for (auto belief_mass : bba_vec) {
    if (belief_mass < 0.0) {
      AWARN << boost::format(" belief mass: %lf is not valid") % belief_mass;
      return false;
    }
  }
  // reset
  // *this = Dst(app_name_);
  bba_vec_ = bba_vec;
  Normalize();
  return true;
}

bool Dst::SetBba(const std::map<uint64_t, double> &bba_map) {
  SelfCheck();
  std::vector<double> bba_vec(dst_data_ptr_->fod_subsets_.size(), 0.0);
  const auto &subsets_ind_map = dst_data_ptr_->subsets_ind_map_;
  for (auto bba_map_iter : bba_map) {
    uint64_t fod_subset = bba_map_iter.first;
    double belief_mass = bba_map_iter.second;
    auto find_res = subsets_ind_map.find(fod_subset);
    if (find_res == subsets_ind_map.end()) {
      AERROR << "the input bba map has invalid fod subset";
      return false;
    }
    if (belief_mass < 0.0) {
      AWARN << boost::format("belief mass: %lf is not valid. Dst name: %s") %
                   belief_mass % app_name_;
      return false;
    }
    bba_vec[find_res->second] = belief_mass;
  }
  // reset
  // *this = Dst(app_name_);
  bba_vec_ = bba_vec;
  Normalize();
  return true;
}

std::string Dst::PrintBba() const {
  SelfCheck();
  static constexpr size_t total_res_size = 10000;
  static constexpr size_t row_res_size = 1000;
  static auto print_row = [](const std::string &row_header,
                             const std::vector<double> &data) {
    std::string row_str = (boost::format("%19s ") % row_header).str();
    row_str.reserve(row_res_size);
    for (auto flt : data) {
      row_str += (boost::format("%20.6lf") % (flt * 100)).str();
    }
    row_str += "\n";
    return row_str;
  };
  std::string res;
  res.reserve(total_res_size);
  res += "\n";
  // output table header
  std::string header = (boost::format("%20s") % " ").str();
  header.reserve(row_res_size);
  const std::vector<std::string> &fod_subset_names =
      dst_data_ptr_->fod_subset_names_;
  for (const auto &fod_subset_name : fod_subset_names) {
    header += (boost::format("%20s") % fod_subset_name).str();
  }
  res += header + "\n";
  res += print_row("belief_mass", bba_vec_);
  // res += print_row("support", support_vec_);
  // res += print_row("uncertainty", uncertainty_vec_);
  // res += print_row("probability", probability_vec_);
  return res;
}

void Dst::ComputeSptPlsUct() const {
  SelfCheck();
  auto resize_space = [](std::vector<double> &vec, size_t size) {
    vec.clear();
    vec.resize(size, 0.0);
  };
  size_t size = bba_vec_.size();
  resize_space(support_vec_, size);
  resize_space(plausibility_vec_, size);
  resize_space(uncertainty_vec_, size);
  const std::vector<std::vector<size_t>> &subset_relations =
      dst_data_ptr_->subset_relations_;
  const std::vector<std::vector<size_t>> &inter_relations =
      dst_data_ptr_->inter_relations_;
  for (size_t i = 0; i < size; ++i) {
    // 对单元素而言，通常 Bel({i}) ≤ BetP(i) ≤ Pl({i})
    // 若 Uct 大，说明信息不一致或不充分（K 高、Θ 高）。
    double &spt = support_vec_[i];   // Bel(A):子集包含关系求和
    double &pls = plausibility_vec_[i]; // Pl(A):交集非空关系求和
    double &uct = uncertainty_vec_[i];  // Uncertainty = Pl − Bel
    const auto &subset_inds = subset_relations[i];
    const auto &inter_inds = inter_relations[i];
    // AINFO << boost::format("inter_size: (%d %d)") % i % inter_inds.size();
    // 子集的mass函数和
    for (auto subset_ind : subset_inds) {
      spt += bba_vec_[subset_ind];
    }
    // 交集的mass函数和
    for (auto inter_ind : inter_inds) {
      pls += bba_vec_[inter_ind];
    }
    // AINFO << boost::format("pls: (%d %lf)") % i % pls;
    // 信度空间的大小
    uct = pls - spt;
  }
}

// use combination_relations to compute all the probability at one time
// m=(card1​/card2​)∗(m1​⊕m2​)
// 和Dempster-Shafer合成方式变形，加了个系数（元素i基数/元素j基数），和混合项的元素的mass函数相乘时，
// 系数比较小，得到的概率值准确
// 该概率值是fusion所需要的概率值，相当于证据推理最后的结果。
void Dst::ComputeProbability() const {
  SelfCheck();
  probability_vec_.clear();
  probability_vec_.resize(bba_vec_.size(), 0.0);
  const auto &combination_relations = dst_data_ptr_->combination_relations_;
  const std::vector<size_t> &fod_subset_cardinalities =
      dst_data_ptr_->fod_subset_cardinalities_;
  for (size_t i = 0; i < combination_relations.size(); ++i) {
    const auto &combination_pairs = combination_relations[i];
    double intersection_card = static_cast<double>(fod_subset_cardinalities[i]);
    for (auto combination_pair : combination_pairs) {
      size_t a_ind = combination_pair.first;
      size_t b_ind = combination_pair.second;
      // 和Dempster-Shafer合成一样，只不过加了个系数（元素i基数/元素j基数）
      probability_vec_[a_ind] +=
          intersection_card /
          static_cast<double>(fod_subset_cardinalities[b_ind]) *
          bba_vec_[b_ind];
    }
  }
}

void Dst::Normalize() {
  SelfCheck();
  double mass_sum = std::accumulate(bba_vec_.begin(), bba_vec_.end(), 0.0);
  if (mass_sum == 0.0) {
    ADEBUG << "mass_sum equal 0!!";
  }
  for (auto &belief_mass : bba_vec_) {
    belief_mass /= mass_sum;
  }
}

// 合成公式： m = m 1 ⊕ m 2  ------   m = m_1 \oplus m_2 m=m1​⊕m2​
// @liuxinyu: 1.计算假设空间的每个元素的融合后的mass函数：对该元素对（交集关系）的mass函数的乘积求和
Dst operator+(const Dst &lhs, const Dst &rhs) {
  CHECK_EQ(lhs.app_name_, rhs.app_name_)
      << boost::format("lhs Dst(%s) is not equal to rhs Dst(%s)") %
             lhs.app_name_ % rhs.app_name_;
  lhs.SelfCheck();
  rhs.SelfCheck();
  Dst res(lhs.app_name_);
  std::vector<double> &resbba_vec_ = res.bba_vec_;
  const auto &combination_relations = lhs.dst_data_ptr_->combination_relations_;
  // 计算假设空间的每个元素的mass函数
  for (size_t i = 0; i < resbba_vec_.size(); ++i) {
    const auto &combination_pairs = combination_relations[i];
    // AINFO << "pairs size: " << combination_pairs.size();
    double &belief_mass = resbba_vec_[i];
    belief_mass = 0.0;
    // 该元素的关系对（交集关系）的mass函数的乘积求和
    for (auto combination_pair : combination_pairs) {
      // AINFO << boost::format("(%d %d)") % combination_pair.first
      //     % combination_pair.second;
      belief_mass += lhs.GetIndBfmass(combination_pair.first) *
                     rhs.GetIndBfmass(combination_pair.second);
    }
    // AINFO << boost::format("belief_mass: %lf") % belief_mass;
  }
  // 除以归一化系数
  res.Normalize();
  return res;
}


// 非假设空间Θ的质量都×w，假设空间Θ变成 1−w + w·m(Θ)。雨雾、眩光等工况很有用
Dst operator*(const Dst &dst, double w) {
  dst.SelfCheck();
  Dst res(dst.app_name_);
  // check w
  if (w < 0.0 || w > 1.0) {
    AERROR << boost::format(
                  "the weight of bba %lf is not valid, return default bba") %
                  w;
    return res;
  }
  size_t fod_loc = dst.dst_data_ptr_->fod_loc_;
  std::vector<double> &resbba_vec_ = res.bba_vec_;
  const std::vector<double> &bba_vec = dst.bba_vec_;
  for (size_t i = 0; i < resbba_vec_.size(); ++i) {
    if (i == fod_loc) {
      resbba_vec_[i] = 1.0 - w + w * bba_vec[i];
    } else {
      resbba_vec_[i] = w * bba_vec[i];
    }
  }
  return res;
}

}  // namespace fusion
}  // namespace perception
}  // namespace apollo
