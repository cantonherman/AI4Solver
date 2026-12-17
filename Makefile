CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Werror
OMPFLAGS ?= -fopenmp
INCFLAGS  = -Iinclude

BUILD_DIR ?= build

.PHONY: all test strict-check clean

all: $(BUILD_DIR)/extract_eigen_features $(BUILD_DIR)/generate_eigen_b_matrix $(BUILD_DIR)/test_eigen_core

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/extract_eigen_features: tools/extract_eigen_features.cpp include/eigen_feature_extractor.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(INCFLAGS) $< -o $@

$(BUILD_DIR)/generate_eigen_b_matrix: tools/generate_eigen_b_matrix.cpp include/eigen_b_generator.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(INCFLAGS) $< -o $@

$(BUILD_DIR)/test_eigen_core: tests/test_eigen_core.cpp include/eigen_feature_extractor.hpp include/eigen_candidate_policy.hpp include/eigen_b_generator.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(INCFLAGS) $< -o $@

test: $(BUILD_DIR)/test_eigen_core
	$(BUILD_DIR)/test_eigen_core

strict-check: | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(INCFLAGS) tests/test_eigen_core.cpp -o $(BUILD_DIR)/test_omp
	$(BUILD_DIR)/test_omp
	$(CXX) $(CXXFLAGS) $(INCFLAGS) tests/test_eigen_core.cpp -o $(BUILD_DIR)/test_noomp
	$(BUILD_DIR)/test_noomp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(INCFLAGS) tools/extract_eigen_features.cpp -o $(BUILD_DIR)/extract_eigen_features
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(INCFLAGS) tools/generate_eigen_b_matrix.cpp -o $(BUILD_DIR)/generate_eigen_b_matrix
	$(CXX) $(CXXFLAGS) $(INCFLAGS) tools/generate_eigen_b_matrix.cpp -o $(BUILD_DIR)/generate_eigen_b_matrix_noomp

clean:
	rm -rf $(BUILD_DIR)
