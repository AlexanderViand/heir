#ifndef BAZEL_CYCLOPS_CYCLOPS_PLANNER_H_
#define BAZEL_CYCLOPS_CYCLOPS_PLANNER_H_

// The functions of Cyclops' planner/include/cyclops_planner.h (at commit
// 6caea7b8314a046617ad79a85f0b643d6fc105fc, which adds the MaxPool2d
// functions), and the constants HEIR uses, for loading the planner at run time.
// The constants keep Cyclops' values; the structs keep its layout.
// header_check.py checks this copy against a Cyclops checkout or release.

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { CYCLOPS_KEY_MODE_INHERIT = 0, CYCLOPS_KEY_MODE_DEFAULT = 1 };
enum { CYCLOPS_BOOT_VARIANT_IMAGINARY_REMOVING = 1 };
enum { CYCLOPS_RING_STANDARD = 0 };
enum { CYCLOPS_BOOT_CIRCUIT_C2S_FIRST = 0 };
enum {
  CYCLOPS_MOD1_COS_HK = 0,
  CYCLOPS_MOD1_COS_HK_EVEN = 1,
  CYCLOPS_MOD1_SIN_CHEBY = 2,
  CYCLOPS_MOD1_COS_CHEBY = 3,
  CYCLOPS_MOD1_EXP_COMPLEX = 4
};
enum {
  CYCLOPS_MOD1_INV_ARCSINE_TAYLOR = 0,
  CYCLOPS_MOD1_INV_ARCSINE_CHEBY = 1
};

typedef struct {
  int type;
  int degree;
  int interval;
  int log_interval_reduction;
  double scaling;
  int inv_degree;
  int inv_type;
  double inv_interval;
} cyclops_mod1;

typedef struct {
  int64_t family;
  int64_t rotation;
  int64_t level;
  int64_t key_mode;
  int64_t required_num_aux;
  int64_t conjugate;
  int64_t rotated_operand;
} cyclops_key;

typedef struct cyclops_params cyclops_params;
typedef struct cyclops_evk_request cyclops_evk_request;

void cyclops_free_error(char* error);

cyclops_params* cyclops_params_create(
    int log_degree, double base_scale, int max_encryption_level,
    const int32_t* level_config, size_t num_level_config,
    const uint64_t* main_primes, size_t num_main_primes,
    const uint64_t* aux_primes, size_t num_aux_primes,
    const uint64_t* ter_primes, size_t num_ter_primes,
    const int32_t additional_base[2], int default_num_aux, int ring_type,
    int word_bits, char** error);
int cyclops_params_set_dense_hamming_weight(cyclops_params* params, int weight,
                                            char** error);
int cyclops_params_set_sparse_hamming_weight(cyclops_params* params, int weight,
                                             char** error);
int cyclops_params_set_max_log_pq(cyclops_params* params, double max_log_pq,
                                  char** error);
int cyclops_params_set_max_key_switch_aux(cyclops_params* params,
                                          int max_key_switch_aux, char** error);
int cyclops_params_set_level_specific_ks(cyclops_params* params, int enabled,
                                         char** error);
void cyclops_params_free(cyclops_params* params);

cyclops_evk_request* cyclops_evk_request_create(void);
int cyclops_evk_request_add_request(cyclops_evk_request* request, int rot_idx,
                                    int level, int key_mode,
                                    int required_num_aux, char** error);
int cyclops_evk_request_request_conjugation_key(cyclops_evk_request* request,
                                                int level, int key_mode,
                                                int required_num_aux,
                                                char** error);
int cyclops_evk_request_request_multiplication_key(cyclops_evk_request* request,
                                                   int level, int key_mode,
                                                   int required_num_aux,
                                                   char** error);
int cyclops_evk_request_request_rotated_multiplication_key(
    cyclops_evk_request* request, int rot_idx, int level, int key_mode,
    int required_num_aux, char** error);
int cyclops_evk_request_request_raised_rotation_key(
    cyclops_evk_request* request, int rot_idx, int level, int required_num_aux,
    char** error);
size_t cyclops_evk_request_keys(const cyclops_evk_request* request,
                                cyclops_key* keys, size_t capacity);
void cyclops_evk_request_free(cyclops_evk_request* request);

int cyclops_add_linear_transform_required_keys(
    cyclops_evk_request* request, const cyclops_params* params, int width,
    const int32_t* diagonal_indices, size_t num_diagonal_indices, int level,
    int hint_num_bs, int hint_num_gs, int key_mode, char** error);
cyclops_mod1 cyclops_default_mod1(void);
int cyclops_add_bootstrap_required_rotations(
    cyclops_evk_request* request, const cyclops_params* params,
    int num_cts_levels, int num_stc_levels, int log_message_ratio,
    const cyclops_mod1* mod1, int num_slots, int variant, int key_mode,
    char** error);
int cyclops_add_bootstrap_circuit_required_rotations(
    cyclops_evk_request* request, const cyclops_params* params,
    int num_cts_levels, int num_stc_levels, int log_message_ratio,
    const cyclops_mod1* mod1, int circuit, const int32_t* bypass,
    size_t num_bypass_phases, int num_slots, int variant, int key_mode,
    char** error);
int cyclops_add_bootstrap_non_dft_required_keys(
    cyclops_evk_request* request, int max_level, int num_cts_levels,
    int num_stc_levels, int log_message_ratio, const cyclops_mod1* mod1,
    int num_slots, int max_slots, int key_mode, char** error);
int cyclops_mod1_depth(const cyclops_mod1* mod1, int log_message_ratio,
                       int* depth, char** error);
int cyclops_add_mod1_required_keys(cyclops_evk_request* request,
                                   const cyclops_mod1* mod1, int level,
                                   int log_message_ratio, int key_mode,
                                   char** error);

// The secret of a ring_chain profile. HEIR does not call the function below.
typedef struct {
  int log_degree;
  int hamming_weight;
  double max_log_pq;
} cyclops_ring_profile;

int cyclops_min_ring_switch_log_degree(const cyclops_params* params, int level,
                                       int min_log_degree,
                                       const cyclops_ring_profile* profiles,
                                       size_t num_profiles, int* log_degree,
                                       char** error);
int cyclops_expand_parameter_set(const char* parameter_set,
                                 const char* bootstrap_profile, char** expanded,
                                 char** error);
int cyclops_resnet20_plan(cyclops_evk_request* request,
                          const char* parameter_set, int word_bits,
                          int relu_alpha, int relu_chebyshev, char** plan,
                          char** error);

typedef struct {
  int total_slots;
  int input_length;
  int window_size;
  int stride;
  int dilation;
  double value_bound;
  double pad_value;
  int compact_output;
  int ceil_mode;
  int output_level;
  int max_stage_diagonals;
  int scaled_input;
  int scaled_output;
} cyclops_max_pool_config;

typedef struct {
  int league_level;
  int league_output_level;
  int output_level;
  int natural_output_level;
  int min_input_level;
} cyclops_max_pool_levels;

cyclops_max_pool_config cyclops_default_max_pool_config(int total_slots,
                                                        int input_length,
                                                        int window_size,
                                                        int stride);
int cyclops_max_pool_minimum_input_level(const cyclops_max_pool_config* config,
                                         int bootstrap_level, int* level,
                                         char** error);
int cyclops_max_pool_minimum_bootstrap_end_level(
    const cyclops_max_pool_config* config, int* level, char** error);
int cyclops_max_pool_plan_levels(const cyclops_max_pool_config* config,
                                 int input_level, int bootstrap_level,
                                 int* fits, cyclops_max_pool_levels* levels,
                                 char** error);
int cyclops_add_max_pool_circuit_required_keys(
    cyclops_evk_request* request, const cyclops_params* params,
    const cyclops_max_pool_config* config, int input_level, int num_cts_levels,
    int num_stc_levels, int log_message_ratio, const cyclops_mod1* mod1,
    int circuit, const int32_t* bypass, size_t num_bypass_phases, int variant,
    int key_mode, char** error);

typedef struct {
  int total_slots;
  int channels;
  int height;
  int width;
  int kernel_height;
  int kernel_width;
  int stride;
  int padding;
  int dilation;
  int gap;
  int physical_height;
  int physical_width;
  double value_bound;
  double pad_value;
  int strategy;
  int output_level;
  int max_stage_diagonals;
  int compact_output;
  int scaled_input;
  int scaled_output;
} cyclops_max_pool_2d_config;

typedef struct {
  int num_passes;
  int min_input_level;
  int output_level;
  int bootstraps;
} cyclops_max_pool_2d_levels;

cyclops_max_pool_2d_config cyclops_default_max_pool_2d_config(
    int total_slots, int channels, int height, int width, int kernel_height,
    int kernel_width, int stride);
int cyclops_max_pool_2d_minimum_input_level(
    const cyclops_max_pool_2d_config* config, int bootstrap_level, int* level,
    char** error);
int cyclops_max_pool_2d_minimum_bootstrap_end_level(
    const cyclops_max_pool_2d_config* config, int* level, char** error);
int cyclops_max_pool_2d_plan_levels(const cyclops_max_pool_2d_config* config,
                                    int input_level, int bootstrap_level,
                                    int* fits,
                                    cyclops_max_pool_2d_levels* levels,
                                    char** error);
int cyclops_add_max_pool_2d_circuit_required_keys(
    cyclops_evk_request* request, const cyclops_params* params,
    const cyclops_max_pool_2d_config* config, int input_level,
    int num_cts_levels, int num_stc_levels, int log_message_ratio,
    const cyclops_mod1* mod1, int circuit, const int32_t* bypass,
    size_t num_bypass_phases, int variant, int key_mode, char** error);

#ifdef __cplusplus
}
#endif

#endif  // BAZEL_CYCLOPS_CYCLOPS_PLANNER_H_
